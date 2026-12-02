"""Does an int8 KV cache keep a long-prompt answer, with and without per-dimension key scales (finding 57)?

The MediaTek int8 cache on the host: fp32 Hugging Face, with keys (after the QK norm and RoPE) and
values (after v_proj) rounded to int8 at one per-tensor scale each, as mediatek-kv8.patch stores
them, and queries rounded to 16 bits, as the A16 graph holds them. The scales are MinMax over
MediaTek's calibration prompts (alpaca.txt, below), as the export's observers measure them. Three
runs on the amber-lantern needle (needle-amber-lantern.txt, 1.3k tokens of PG19 with a seven-digit
code in it, the prompt the Dimensity tablets ran):

1. fp32: the reference answer.
2. int8 cache: what the published W4 A16 KV8 builds do.
3. int8 cache with pipeline/mtk_kfold.py's per-dimension key scales folded into the weights,
   measured on the same prompts: what the export does from commit c0bf2c1.

    python docs/research/evidence/mtk-kv8-key-scales.py --model Qwen/Qwen3-0.6B [--codes <mtk-gptq dir>]

Runs on a GPU when there is one. --codes puts a pipeline/mtk_gptq.py solve's 4-bit weights in
place of the fp32 linears (untied head, fp32 embedding), as the export does.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline import mtk_gptq, mtk_kfold  # noqa: E402

# ExecuTorch examples/mediatek/aot_utils/llm_utils/prompts/alpaca.txt, the prompts MediaTek's
# scripts calibrate on (all but LFM2's streaming calibration).
ALPACA = [
    "Tell me about alpacas.",
    "Tell me about the president of Mexico in 2019.",
    "Tell me about the king of France in 2019.",
    "List all Canadian provinces in alphabetical order.",
    "Write a Python program that prints the first 10 Fibonacci numbers.",
    "Write a program that prints the numbers from 1 to 100. But for multiples of three print 'Fizz' instead of "
    "the number and for the multiples of five print 'Buzz'. For numbers which are multiples of both three and "
    "five print 'FizzBuzz'.",
    "Tell me five words that rhyme with 'shock'.",
    "Translate the sentence 'I have no mouth but I must scream' into Spanish.",
    "Count up from 1 to 500.",
]
NEEDLE = Path(__file__).with_name("needle-amber-lantern.txt")


def render(tok, text: str) -> list[int]:
    ids = tok.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False
    )
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--codes", type=Path, help="a pipeline/mtk_gptq.py solve (codes.safetensors)")
    ap.add_argument("--new-tokens", type=int, default=24)
    ap.add_argument("--needle", type=Path, default=NEEDLE, help="the user turn to ask (default: the 1.3k needle)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="eager")
    model = model.to(device).eval()
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    lay = mtk_kfold.layout(cfg.model_type)
    modeling = importlib.import_module(type(model).__module__)
    samples = [render(tok, p) for p in ALPACA]
    needle = render(tok, args.needle.read_text(encoding="utf-8"))

    if args.codes:
        solved, _ = mtk_gptq.read_codes(args.codes / mtk_gptq.CODES_FILE)
        emb = model.model.embed_tokens.weight.detach().clone()
        state = model.state_dict()
        for key, (codes, scale, zp) in solved.items():
            w = mtk_gptq.dequantize(codes, scale, zp).to(device)
            if key == "lm_head.weight":
                model.lm_head.weight = torch.nn.Parameter(w)  # untied, as mtk_gptq.apply writes it
            else:
                state[key].copy_(w)
        model.model.embed_tokens.weight = torch.nn.Parameter(emb)

    def q8(x, m):
        s = m / 127
        return torch.clamp(torch.round(x / s), -128, 127) * s

    def q16(x, m):
        s = m / 32767
        return torch.clamp(torch.round(x / s), -32768, 32767) * s

    st = {"mode": None, "layer": 0, "k": {}, "q": {}, "v": {}}

    def keep(name, i, x):
        m = x.detach().abs().max()
        st[name][i] = torch.maximum(st[name][i], m) if i in st[name] else m

    rope = modeling.apply_rotary_pos_emb

    def rope_int8(q, k, cos, sin, *a, **kw):
        q, k = rope(q, k, cos, sin, *a, **kw)
        i = st["layer"]
        if st["mode"] == "observe":
            keep("k", i, k)
            keep("q", i, q)
        elif st["mode"] == "int8":
            q, k = q16(q, st["q"][i]), q8(k, st["k"][i])
        return q, k

    modeling.apply_rotary_pos_emb = rope_int8

    def v_int8(_m, _a, out, i):
        if st["mode"] == "observe":
            keep("v", i, out)
        elif st["mode"] == "int8":
            return q8(out, st["v"][i])
        return out

    for i, layer in enumerate(model.model.layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        attn.register_forward_pre_hook(lambda _m, _a, _kw, i=i: st.__setitem__("layer", i), with_kwargs=True)
        attn.v_proj.register_forward_hook(lambda m, a, out, i=i: v_int8(m, a, out, i))

    def observe():
        st.update(mode="observe", k={}, q={}, v={})
        with torch.no_grad():
            for ids in samples:
                model(torch.tensor([ids], device=device))
        st["mode"] = None

    def generate(mode):
        st["mode"] = mode
        with torch.no_grad():
            out = model.generate(
                torch.tensor([needle], device=device),
                max_new_tokens=args.new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        st["mode"] = None
        return tok.decode(out[0, len(needle) :].tolist())

    result = {"model": args.model, "weights": "gptq" if args.codes else "fp32", "needle_tokens": len(needle)}
    observe()
    result["fp32"] = generate(None)
    result["int8 cache"] = generate("int8")

    r = mtk_kfold.measure(model, samples, lay)
    scales = {i: mtk_kfold.scales(v, lay.k_norm is None) for i, v in r.items()}
    state = {k: v.clone() for k, v in model.state_dict().items()}
    mtk_kfold.fold(state, scales, lay, cfg.num_attention_heads, head_dim)
    model.load_state_dict({k: v.to(device) for k, v in state.items()})
    observe()
    result["int8 cache, folded keys"] = generate("int8")
    gains = sorted(float((1 / s).median()) for s in scales.values())
    result["median key-step gain"] = round(gains[len(gains) // 2], 1)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
