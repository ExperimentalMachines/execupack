"""GPTQ onto MediaTek's 4-bit weight grid, solved on the CPU once per model, applied to every window.

What NeuroPilot's 4-bit weights are (backends/mediatek/quantizer/qconfig.py, get_a16w4_quant_config,
which NeuropilotQuantizer calls with is_per_channel=True): one scale and zero point per output row,
across the whole input dimension (no groups), asymmetric over [-8, 7], from
PerChannelMinMaxObserver (eps 1e-6), then round to nearest. ``mtk_w4`` is that, in torchao's
arithmetic.

The solve fixes each row's grid from the row as it is (its min and max, as the observer will
measure them) and runs GPTQ on that grid: blocks of 128, 1% damping, the Hessian over
pipeline/calibration.py's rows (the app's prompt and tools, general prompts, each continued by the
fp32 model's own greedy reply; the app head counted once), layer by layer on a model whose earlier
layers are already rounded. For MediaTek's observer to find the same grid in the solved weights,
each row must still reach both ends of it, so the column holding the row's minimum is pinned to
code -8 and the one holding its maximum to 7, and GPTQ carries the pin's error forward like any
other rounding. The observer then recovers the solve's scale and zero point and rounding returns
the solve's codes exactly; ``check`` measures that on every linear and the solve refuses to write
codes that would not survive it. So the export quantizes to what was solved without the quantizer,
the export or the runner knowing GPTQ ran.

The output head is solved too (NeuroPilot quantizes it per vocabulary row). A tied head is written
untied and the config says so, so the token embedding table the runner reads stays the original.

Activations are 16-bit on MediaTek (A16W4), so unlike pipeline/solve.py nothing is fake-quantized
while the Hessians are taken.

First solved on a GPU for docs/research finding 49 (gate passes of 12, plain rounding to GPTQ:
Llama-3.2-1B 0 to 12, Qwen3-1.7B 1 to 11, LFM2.5-1.2B 0 to 8). This is the same solve on the CPU,
layer by layer from captured inputs as pipeline/solve.py does it, instead of re-running the model
from the embeddings for every layer.

Two commands:

    python -m pipeline mtk-solve <model> --out <dir>      # codes.safetensors + mtk-gptq.json
    python -m pipeline.mtk_gptq apply --codes <dir> --weights <export weights dir> --model-type <t>

``apply`` runs in MediaTek's tool environment (export_mtk), where torch is.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

QMIN, QMAX, EPS = -8, 7, 1e-6
DAMP = 0.01
BLOCK = 128
CODES_FILE = "codes.safetensors"
LOG_FILE = "mtk-gptq.json"
# What MediaTek's modeling files read an untied head as (models/llm_models/modeling_lfm2.py:
# f"{prefix}lm_head.weight" with prefix "model."; modeling_common.py and modeling_gemma.py:
# "lm_head.weight").
HEAD_KEYS = {"lfm2": "model.lm_head.weight"}
# The keys that untie the head in each family's MediaTek config (configuration_lfm2.py pops
# tie_embedding; the others read tie_word_embeddings).
UNTIE = {"tie_word_embeddings": False, "tie_embedding": False}


def _torch():
    import torch

    return torch


def mtk_w4(w):
    """``w`` (rows x inputs) through NeuroPilot's 4-bit weight quantizer and back."""
    torch = _torch()
    mn = w.amin(1, keepdim=True).clamp(max=0)
    mx = w.amax(1, keepdim=True).clamp(min=0)
    scale = torch.clamp((mx - mn) / float(QMAX - QMIN), min=EPS)
    zp = torch.clamp(QMIN - torch.round(mn / scale), QMIN, QMAX)
    q = torch.clamp(torch.round(w * (1.0 / scale)) + zp, QMIN, QMAX)
    return (q - zp) * scale


def dequantize(codes, scale, zero_point):
    """The fp32 weights ``codes`` stand for. The solve checks and the export writes exactly this,
    so both see the same bits."""
    torch = _torch()
    return (codes.to(torch.float32) - zero_point.to(torch.float32).unsqueeze(1)) * scale.to(torch.float32).unsqueeze(1)


def check(deq, codes) -> dict:
    """Whether MediaTek's observer, measuring ``deq``, rounds it back to ``codes``."""
    torch = _torch()
    mn = deq.amin(1, keepdim=True).clamp(max=0)
    mx = deq.amax(1, keepdim=True).clamp(min=0)
    scale = torch.clamp((mx - mn) / float(QMAX - QMIN), min=EPS)
    zp = torch.clamp(QMIN - torch.round(mn / scale), QMIN, QMAX)
    back = torch.clamp(torch.round(deq * (1.0 / scale)) + zp, QMIN, QMAX)
    return {"mismatched": int((back != codes.to(back.dtype)).sum()), "elements": codes.numel()}


def solve_weight(weight, hessian):
    """GPTQ for one linear on NeuroPilot's per-row 4-bit grid: (codes int8, scale, zero point)."""
    torch = _torch()
    w = weight.clone().float()
    out_f, in_f = w.shape
    h = hessian.double().clone()
    dead = torch.diag(h) == 0
    h[dead, dead] = 1
    w[:, dead] = 0
    h += torch.eye(in_f, dtype=h.dtype) * (DAMP * torch.diag(h).mean())
    chol = torch.linalg.cholesky(h)
    hinv = torch.linalg.cholesky(torch.cholesky_inverse(chol), upper=True).float()

    mn = w.amin(1).clamp(max=0)
    mx = w.amax(1).clamp(min=0)
    scale = torch.clamp((mx - mn) / float(QMAX - QMIN), min=EPS)
    inv = 1.0 / scale
    zp = torch.clamp(QMIN - torch.round(mn / scale), QMIN, QMAX)
    lo, hi = w.argmin(1), w.argmax(1)
    pin_lo, pin_hi = zp > QMIN, zp < QMAX  # a clamped zero point sits at 0, which the observer clamps to anyway
    codes = torch.zeros_like(w)
    for b0 in range(0, in_f, BLOCK):
        b1 = min(b0 + BLOCK, in_f)
        wb = w[:, b0:b1].clone()
        eb = torch.zeros_like(wb)
        hb = hinv[b0:b1, b0:b1]
        for i in range(b1 - b0):
            col = b0 + i
            c = wb[:, i]
            q = torch.clamp(torch.round(c * inv) + zp, QMIN, QMAX)
            q = torch.where(pin_lo & (lo == col), torch.full_like(q, QMIN), q)
            q = torch.where(pin_hi & (hi == col), torch.full_like(q, QMAX), q)
            codes[:, col] = q
            err = (c - (q - zp) * scale) / hb[i, i]
            wb[:, i:] -= err.unsqueeze(1) * hb[i, i:].unsqueeze(0)
            eb[:, i] = err
        w[:, b1:] -= eb @ hinv[b0:b1, b1:]
    return codes.to(torch.int8), scale.float(), zp.to(torch.int8)


def hessian_error(weight, deq, hessian) -> float:
    """tr((W - Q) H (W - Q)^T) per row: the output error the solve minimises."""
    d = (weight - deq).double()
    return float(((d @ hessian.double()) * d).sum() / weight.shape[0])


def pack(codes):
    """int8 codes in [-8, 7], two to a byte (an even number of columns, which every linear has)."""
    torch = _torch()
    u = (codes.to(torch.int16) + 8).to(torch.uint8)
    if u.shape[1] % 2:
        raise ValueError(f"odd input width {u.shape[1]}")
    return u[:, 0::2] | (u[:, 1::2] << 4)


def unpack(packed):
    torch = _torch()
    low = (packed & 0x0F).to(torch.int16) - 8
    high = (packed >> 4).to(torch.int16) - 8
    return torch.stack((low, high), dim=2).reshape(packed.shape[0], -1).to(torch.int8)


class _Stop(Exception):
    pass


def _layers(model):
    """The decoder layers of a Hugging Face causal LM."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise ValueError(f"no .model.layers on {type(model).__name__}")
    return layers


def solve_model(model, rows, head: bool = True, log=print) -> tuple[dict, dict]:
    """Solve every linear of every layer, then the head: ``{weight key: (codes, scale, zp)}`` and a log.

    ``rows`` is calibration.sequences' output, ``(token ids, first position to count)``. Each
    layer's inputs are captured once from the full model (with the per-layer arguments Hugging
    Face passes it: Gemma 3 gives sliding and global layers different masks and RoPE tables), then
    carried layer to layer through the rounded layers.
    """
    torch = _torch()
    from torch import nn

    layers = _layers(model)
    calls: list[list[tuple]] = [[] for _ in layers]  # per layer, per row: (args[1:], kwargs)
    hidden: list = []

    def capture(index):
        def hook(module, args, kwargs):
            if index == 0:
                hidden.append(args[0] if args else kwargs["hidden_states"])
            rest = dict(kwargs)
            rest.pop("hidden_states", None)
            calls[index].append((tuple(args[1:]), rest))
            if index == len(layers) - 1:
                raise _Stop

        return hook

    handles = [layer.register_forward_pre_hook(capture(i), with_kwargs=True) for i, layer in enumerate(layers)]
    with torch.no_grad():
        for ids, _ in rows:
            try:
                model(torch.tensor([ids], dtype=torch.long), use_cache=False)
            except _Stop:
                pass
    for h in handles:
        h.remove()

    keeps = [keep for _, keep in rows]
    row = [0]

    def counted(x):
        start = keeps[row[0]]
        return (x[:, start:, :] if x.dim() == 3 else x[start:]).reshape(-1, x.shape[-1])

    solved: dict = {}
    log_rows: dict = {}
    mismatched = 0
    started = time.time()
    prefix = "model." if hasattr(model, "model") else ""
    with torch.no_grad():
        for index, layer in enumerate(layers):
            linears = {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}
            hess = {n: torch.zeros(m.in_features, m.in_features) for n, m in linears.items()}
            counts = dict.fromkeys(linears, 0)
            hooks = []
            for name, module in linears.items():

                def accumulate(mod, args, name=name, hess=hess, counts=counts):
                    x = counted(args[0]).float()
                    if x.shape[0]:
                        hess[name] += x.T @ x
                        counts[name] += x.shape[0]

                hooks.append(module.register_forward_pre_hook(accumulate))
            for i, (args, kwargs) in enumerate(calls[index]):
                row[0] = i
                layer(hidden[i], *args, **kwargs)
            for h in hooks:
                h.remove()
            for name, module in linears.items():
                h = hess[name] / max(counts[name], 1)
                weight = module.weight.data.float()
                codes, scale, zp = solve_weight(weight, h)
                deq = dequantize(codes, scale, zp)
                verdict = check(deq, codes)
                mismatched += verdict["mismatched"]
                key = f"{prefix}layers.{index}.{name}.weight"
                log_rows[key] = {
                    "rtn": hessian_error(weight, mtk_w4(weight), h),
                    "gptq": hessian_error(weight, deq, h),
                    **verdict,
                }
                module.weight.data = deq.to(module.weight.dtype)
                solved[key] = (codes, scale, zp)
            hess = None
            for i, (args, kwargs) in enumerate(calls[index]):
                out = layer(hidden[i], *args, **kwargs)
                hidden[i] = out[0] if isinstance(out, tuple | list) else out
            ratios = [v["gptq"] / max(v["rtn"], 1e-30) for k, v in log_rows.items() if f"layers.{index}." in k]
            log(
                f"layer {index}: GPTQ/RTN output error {min(ratios):.2f}-{max(ratios):.2f}, "
                f"mismatches {mismatched} ({time.time() - started:.0f} s)"
            )
        calls.clear()
        hidden.clear()

        if head:
            lm_head = model.get_output_embeddings()
            width = lm_head.in_features
            h = torch.zeros(width, width)
            positions = 0

            def head_hook(mod, args):
                nonlocal h, positions
                x = counted(args[0]).float()
                h += x.T @ x
                positions += x.shape[0]
                raise _Stop

            handle = lm_head.register_forward_pre_hook(head_hook)
            for i, (ids, _) in enumerate(rows):
                row[0] = i
                try:
                    model(torch.tensor([ids], dtype=torch.long), use_cache=False)
                except _Stop:
                    pass
            handle.remove()
            h = h / max(positions, 1)
            weight = lm_head.weight.data.float()
            codes, scale, zp = solve_weight(weight, h)
            deq = dequantize(codes, scale, zp)
            verdict = check(deq, codes)
            mismatched += verdict["mismatched"]
            log_rows["lm_head.weight"] = {
                "rtn": hessian_error(weight, mtk_w4(weight), h),
                "gptq": hessian_error(weight, deq, h),
                **verdict,
            }
            solved["lm_head.weight"] = (codes, scale, zp)
            head_row = log_rows["lm_head.weight"]
            log(f"head: GPTQ/RTN output error {head_row['gptq'] / max(head_row['rtn'], 1e-30):.2f}")
    if mismatched:
        raise ValueError(f"{mismatched} weights would not round back to their solved codes")
    return solved, {"linears": log_rows, "mismatched": mismatched, "seconds": round(time.time() - started, 1)}


def write_codes(solved: dict, out_dir: Path, meta: dict) -> Path:
    from safetensors.torch import save_file

    tensors = {}
    for key, (codes, scale, zp) in solved.items():
        tensors[f"{key}.codes"] = pack(codes).contiguous()
        tensors[f"{key}.scale"] = scale.contiguous()
        tensors[f"{key}.zero_point"] = zp.contiguous()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / CODES_FILE
    save_file(tensors, str(path), metadata={"format": "pt", "meta": json.dumps(meta)})
    return path


def read_codes(path: Path) -> tuple[dict, dict]:
    from safetensors import safe_open

    solved = {}
    with safe_open(str(path), framework="pt") as f:
        meta = json.loads(f.metadata()["meta"])
        for name in f.keys():
            if name.endswith(".codes"):
                key = name[: -len(".codes")]
                codes = unpack(f.get_tensor(name))
                solved[key] = (codes, f.get_tensor(f"{key}.scale"), f.get_tensor(f"{key}.zero_point"))
    return solved, meta


def run(model_id: str, revision: str, out_dir: Path, work_dir: Path, head: bool = True) -> dict:
    """Download, calibrate and solve one model; write ``codes.safetensors`` and ``mtk-gptq.json``."""
    import gc
    import os

    torch = _torch()
    from transformers import AutoTokenizer

    from pipeline import calibration, eligibility, hub, settings
    from pipeline.exporting import ExportError
    from pipeline.solve import teacher

    torch.set_num_threads(os.cpu_count() or 1)
    cfg = settings.load()
    source = hub.fetch(model_id, revision)
    verdict = eligibility.evaluate(source, cfg)
    if verdict.reasons:
        raise ExportError(f"{model_id} is not eligible: {'; '.join(verdict.reasons)}")
    if verdict.backends["mtk"] is not None:
        raise ExportError(f"{model_id} cannot be exported to mtk: {verdict.backends['mtk']}")
    src_dir = work_dir / "source"
    print(f"==> mtk-solve {model_id}@{source.sha[:12]} on {torch.get_num_threads()} threads")
    hub.download(source, src_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(src_dir))
    model, generate = teacher(src_dir)
    started = time.time()
    rows = calibration.sequences(generate, tokenizer)
    calibrated = time.time() - started
    del generate
    gc.collect()

    tied = model.get_output_embeddings().weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    if head and tied:
        from torch import nn

        model.get_output_embeddings().weight = nn.Parameter(model.get_output_embeddings().weight.detach().clone())
    solved, log = solve_model(model, rows, head=head)
    meta = {
        "model_id": model_id,
        "revision": source.sha,
        "model_type": source.config.get("model_type"),
        "grid": {"qmin": QMIN, "qmax": QMAX, "per": "output row", "observer": "min-max", "pinned_extremes": True},
        "head": head,
        "untie_head": bool(head and tied),
        "config_overrides": UNTIE if head and tied else {},
        "rows": len(rows),
        "positions": sum(len(ids) - keep for ids, keep in rows),
        "calibration_seconds": round(calibrated, 1),
        "solve_seconds": log["seconds"],
        "mismatched": log["mismatched"],
        "threads": torch.get_num_threads(),
    }
    path = write_codes(solved, out_dir, meta)
    (out_dir / LOG_FILE).write_text(json.dumps({**meta, "linears": log["linears"]}, indent=1) + "\n", encoding="utf-8")
    print(f"==> wrote {path} ({len(solved)} linears, {path.stat().st_size:,} B)")
    return meta


def apply(codes_dir: Path, weight_dir: Path, model_type: str) -> dict:
    """Replace the solved linears in an export's downloaded checkpoint with their fp32 solved
    weights (dequantize), written as one model.safetensors; untie the head in config.json if the
    solve did. Returns what the export report records."""
    import hashlib

    from safetensors.torch import load_file, save_file

    codes_path = codes_dir / CODES_FILE
    solved, meta = read_codes(codes_path)
    files = sorted(weight_dir.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"{weight_dir} holds no .safetensors")
    state = {}
    for f in files:
        state.update(load_file(str(f)))
    replaced = 0
    for key, (codes, scale, zp) in solved.items():
        target = HEAD_KEYS.get(model_type, key) if key == "lm_head.weight" else key
        if key != "lm_head.weight" and key not in state:
            raise SystemExit(f"solved {key} is not in the checkpoint")
        expected = state.get(target, state.get(key))
        deq = dequantize(codes, scale, zp)
        if expected is not None and tuple(expected.shape) != tuple(deq.shape):
            raise SystemExit(f"solved {key} is {tuple(deq.shape)}, the checkpoint's is {tuple(expected.shape)}")
        state.pop(key, None)
        state[target] = deq.contiguous()
        replaced += 1
    for f in files:
        f.unlink()
    for index in weight_dir.glob("*.safetensors.index.json"):
        index.unlink()
    out = weight_dir / "model.safetensors"
    save_file(state, str(out), metadata={"format": "pt"})
    overrides = meta.get("config_overrides") or {}
    if overrides:
        config_path = weight_dir / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.update(overrides)
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    digest = hashlib.sha256(codes_path.read_bytes()).hexdigest()
    return {
        "method": "gptq",
        "codes_sha256": digest,
        "replaced": replaced,
        "config_overrides": overrides,
        **{k: meta[k] for k in ("rows", "positions", "head", "solve_seconds", "mismatched", "revision") if k in meta},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="apply MediaTek GPTQ codes to an export's checkpoint")
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("apply")
    a.add_argument("--codes", required=True, type=Path)
    a.add_argument("--weights", required=True, type=Path)
    a.add_argument("--model-type", required=True)
    a.add_argument("--report", type=Path, help="write what was applied here (JSON)")
    args = ap.parse_args()
    result = apply(args.codes, args.weights, args.model_type)
    print(json.dumps(result))
    if args.report:
        args.report.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
