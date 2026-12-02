"""Host simulation of the NeuroPilot A16 path, to tell calibration apart from everything else on the tablet.

MediaTek's own llama.py chunks (the patched examples/mediatek), prepared with the export's quantizer (A16W4 with the
8-bit cache, kv8.py), calibrated one of two ways, converted to fake-quant graphs (q/dq in fp32) and run on the
exact prompt ids the tablet ran (cases.json from collect.py). Modes:
  fp32    the same chunks unquantized (the control: must find every needle)
  alpaca  calibrated the way every non-LFM build before 54ce7a3 was: MediaTek's nine alpaca.txt prompts in the
          preformatter template, prompt plus response_cap greedy replies
  corpus  calibrated on the long-context corpus (pipeline/mtk_corpus.py), as mediatek-streaming-calibration.patch does
Both calibrations go through streaming_cal: one prompt per pass, every chunk observing the fp32 chunks' outputs, the
same ranges MediaTek's Arrow round trip records from the same ids.

usage: sim_a16.py --examples <examples/mediatek> --weights <export-prepared weight dir> --cases cases.json
                  --model <cases key> --window 4096 --chunks 4 --corpus calib.jsonl --out sim.json [--modes ...]
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import types

import torch


def stub_neuropilot():
    """The quantizer needs none of the compiler; the package's __init__ imports it anyway."""
    for name in ("mtk_converter", "mtk_converter.python", "mtk_converter.python.converters",
                 "mtk_converter.python.converters.pytorch", "mtk_neuron"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["mtk_converter.python.converters.pytorch"].importer_v2 = types.ModuleType("importer_v2")


def load_llama(examples):
    os.environ["MTK_KV_BITS"] = "8"
    os.chdir(examples)
    sys.path.insert(0, examples)
    stub_neuropilot()
    spec = importlib.util.spec_from_file_location("mtk_llama", os.path.join(examples, "model_export_scripts/llama.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Chunks:
    def __init__(self, L, weights, chunks, window, prompt_tokens=128):
        self.L = L
        cfg_path = os.path.join(weights, "config.json")
        self.config, weight_dir, tok_class, chunk_class = L.resolve_model_classes(cfg_path)
        c = self.config
        self.tokenizer = tok_class.from_pretrained(weight_dir)
        self.head_dim = int(c.hidden_size / c.num_attention_heads)
        self.nb = [(c.num_hidden_layers // chunks) + (i < (c.num_hidden_layers % chunks)) for i in range(chunks)]
        state = L.load_checkpoints(weight_dir)
        self.embedding = L.get_embedding_layer(c, weight_dir, state)
        self.models = []
        for i, n in enumerate(self.nb):
            m = chunk_class(c, n, chunk_idx=i, dtype=torch.float32, include_tail=(i == chunks - 1), jit_trace=True)
            self.models.append(m.load_weights(state, sum(self.nb[:i])))
        del state
        self.rot = L.get_master_rot_emb(c, dtype=torch.float32)
        self.window, self.prompt_tokens = window, prompt_tokens

    def new_cache(self):
        return self.L.reset_cache(len(self.models), self.config.num_key_value_heads, self.nb, self.head_dim, self.window)

    def prepare(self, precision="A16W4"):
        return [self.L.prepare_chunk(m, precision, self.prompt_tokens, self.window)[0] for m in self.models]

    def calibrate(self, prepared, samples, eos, response_cap):
        self.L.calibrate_streaming(samples, self.models, prepared, self.embedding, self.rot, self.nb,
                                   self.config.num_key_value_heads, self.head_dim, self.window,
                                   self.prompt_tokens, torch.tensor(eos), response_cap)

    def step(self, graphs, ids, cache, seq):
        hidden = self.embedding(torch.tensor([ids], dtype=torch.int32))
        n = hidden.shape[1]
        mask = self.L.generate_mask(self.window, seq, n, n)
        pos = self.rot[:, :, seq: seq + n, :]
        with torch.no_grad():
            for i, g in enumerate(graphs):
                layers = torch.split(cache[i], 1, dim=0)
                out = g(hidden, mask, pos, *layers)
                hidden = out[0]
                cache[i] = torch.cat(out[1: 1 + len(layers)], dim=0).clone()
        return hidden, cache

    def generate(self, graphs, ids, max_new, stop):
        cache, seq = self.new_cache(), 0
        for s in range(0, len(ids), self.prompt_tokens):
            block = ids[s: s + self.prompt_tokens]
            logits, cache = self.step(graphs, block, cache, seq)
            seq += len(block)
        out = []
        for _ in range(max_new):
            nxt = int(torch.argmax(logits[0, -1]))
            if nxt in stop:
                break
            out.append(nxt)
            logits, cache = self.step(graphs, [nxt], cache, seq)
            seq += 1
        return out


def alpaca_samples(L, examples, tok, template):
    pre = L.Preformatter(os.path.join(examples, "aot_utils/llm_utils/preformatter_templates", template))
    lines = [x for x in open(os.path.join(examples, "aot_utils/llm_utils/prompts/alpaca.txt")).read().splitlines() if x.strip()]
    return [tok(pre.generate_prompt(x), return_tensors="pt")["input_ids"][0].tolist() for x in lines]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--window", type=int, default=4096)
    ap.add_argument("--chunks", type=int, required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--preformatter", default="qwen.json")
    ap.add_argument("--response-cap", type=int, default=9)
    ap.add_argument("--modes", default="fp32,alpaca,corpus")
    ap.add_argument("--kinds", default="needle,smoke")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ranges", action="store_true", help="compare the two calibrations' observer ranges instead")
    a = ap.parse_args()
    if a.ranges:
        return compare_ranges(a)
    examples, weights, cases_path, out_path, corpus = (os.path.abspath(p) for p in (a.examples, a.weights, a.cases, a.out, a.corpus))
    torch.manual_seed(0)
    L = load_llama(examples)
    from aot_utils.llm_utils import streaming_cal
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e

    ch = Chunks(L, weights, a.chunks, a.window)
    tok = ch.tokenizer
    eos = tok.eos_token_id
    stop = {eos, *([ch.config.eos_token_id] if isinstance(ch.config.eos_token_id, int) else (ch.config.eos_token_id or []))}
    wkey = f"{a.window // 1024}k"
    tests = {k: v for k, v in json.load(open(cases_path))[a.model][wkey].items() if v.get("kind") in a.kinds.split(",")}
    try:
        out = json.load(open(out_path))
    except FileNotFoundError:
        out = {}
    for mode in a.modes.split(","):
        t0 = time.time()
        if mode == "fp32":
            graphs = ch.models
        else:
            prepared = ch.prepare()
            samples = alpaca_samples(L, examples, tok, a.preformatter) if mode == "alpaca" else streaming_cal.load_jsonl(corpus)
            print(f"{mode}: calibrating {len(samples)} samples ({sum(map(len, samples))} tokens)", flush=True)
            ch.calibrate(prepared, samples, eos, a.response_cap)
            graphs = [convert_pt2e(p, fold_quantize=False) for p in prepared]
        print(f"{mode}: ready in {time.time() - t0:.0f}s", flush=True)
        res = out.setdefault(mode, {})
        for name, case in tests.items():
            if name in res:
                continue
            ids = json.loads(case["prompt_ids"]) if isinstance(case["prompt_ids"], str) else case["prompt_ids"]
            gen = ch.generate(graphs, ids, int(case.get("max_response", 24)), stop)
            text = tok.decode(gen, skip_special_tokens=True)
            res[name] = {"ids": gen, "text": text, "pass": case.get("expect", "") in text}
            json.dump(out, open(out_path, "w"))
            print(f"{mode} {name} {'PASS' if res[name]['pass'] else 'fail'}: {text[:80]!r}", flush=True)
        n = sum(r["pass"] for k, r in res.items() if k.startswith("needle"))
        print(f"== {mode}: needles {n}/{sum(1 for k in res if k.startswith('needle'))}", flush=True)



def ranges(prepared):
    """Every activation observer's range in each prepared chunk, keyed by the node it observes."""
    out = {}
    for ci, g in enumerate(prepared):
        users = {}
        for node in g.graph.nodes:
            if node.op == "call_module" and "activation_post_process" in str(node.target):
                src = node.args[0]
                users[str(node.target)] = f"{getattr(src, 'name', src)}|{getattr(src, 'target', '')}"
        for name, mod in g.named_modules():
            if hasattr(mod, "min_val") and name in users and mod.min_val.numel() == 1:
                out[f"{ci}:{users[name]}"] = [float(mod.min_val), float(mod.max_val)]
    return out


def compare_ranges(a):
    torch.manual_seed(0)
    L = load_llama(os.path.abspath(a.examples))
    from aot_utils.llm_utils import streaming_cal
    ch = Chunks(L, os.path.abspath(a.weights), a.chunks, a.window)
    res = {}
    for mode in ("alpaca", "corpus"):
        prepared = ch.prepare()
        samples = alpaca_samples(L, os.path.abspath(a.examples), ch.tokenizer, a.preformatter) if mode == "alpaca" \
            else streaming_cal.load_jsonl(os.path.abspath(a.corpus))
        ch.calibrate(prepared, samples, ch.tokenizer.eos_token_id, a.response_cap)
        res[mode] = ranges(prepared)
        print(mode, len(res[mode]), "observers", flush=True)
    json.dump(res, open(a.out, "w"))
    rows = []
    for k, (lo, hi) in res["corpus"].items():
        if k in res["alpaca"]:
            alo, ahi = res["alpaca"][k]
            amax, cmax = max(abs(alo), abs(ahi)), max(abs(lo), abs(hi))
            rows.append((cmax / max(amax, 1e-9), k, amax, cmax))
    rows.sort(reverse=True)
    for r, k, amax, cmax in rows[:40]:
        print(f"{r:8.2f}x  alpaca {amax:12.4f}  corpus {cmax:12.4f}  {k}", flush=True)
    by_op = {}
    for r, k, _, _ in rows:
        op = k.split("|")[-1]
        by_op.setdefault(op, []).append(r)
    for op, rs in sorted(by_op.items(), key=lambda x: -max(x[1])):
        rs.sort()
        print(f"{op:60s} n={len(rs):4d} median {rs[len(rs)//2]:7.2f}x max {rs[-1]:7.2f}x", flush=True)


if __name__ == "__main__":
    main()
