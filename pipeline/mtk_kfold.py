"""Per-dimension key scales for the int8 KV cache, folded into the weights (docs/research finding 57).

The 8-bit cache (mediatek-kv8.patch) gives each cache tensor one symmetric int8 scale: a
per-tensor int8 input is what mtk_converter compiles. Keys are lopsided across head dimensions.
In Qwen3-0.6B, layer 0's k_norm weight is 96.5 in one dimension against a median of 2.3, so the
largest key is 516 and the median dimension's 5. At one scale of 516/127 most keys round to 0 or
±1 step, and the model loses its long-prompt answers (finding 56). Values are not lopsided like
that and stay as they are.

So each key dimension c gets a scale s_c = r_c / max(r) <= 1, where r_c is the largest magnitude
it reaches. Keys are divided by s and queries multiplied by it. q.k is unchanged, and after the
division every key dimension spans the same range, so one int8 scale fits them all: per-dimension
int8 keys inside a per-tensor int8 cache. Measured on the host (fp32 Hugging Face, the needle
prompt the tablet ran, queries rounded to 16 bits as the A16 graph holds them): per-tensor int8
keys answer wrong, folded keys answer exactly as fp32, with fp32 and with GPTQ weights.

The scale lives in the weights, so the graph, the converter and the runner do not change:

- RoPE rotates dimension pairs (c, c + d/2) (MediaTek's apply_rotary_pos_emb_mtk, modeling_common.py,
  as Hugging Face's rotate_half), so both halves of a pair get one scale. It then commutes with
  the rotation, and r is measured before RoPE as the pair's magnitude sqrt(k_c^2 + k_{c+d/2}^2),
  which bounds what either half reaches at any position.
- Models with a QK norm (Qwen3 k_norm/q_norm, LFM2 k_layernorm/q_layernorm, Gemma 3 k_norm/q_norm
  as x * (1 + w)) carry it in the norm weights, which are one head_dim vector shared by every head,
  so s is per dimension, the maximum over heads.
- Llama-family models carry it in the rows of k_proj and q_proj, so s can be per (kv head,
  dimension); each query head takes its kv head's scale. NeuroPilot's 4-bit grid is per row
  (pipeline/mtk_gptq.py), and a row multiplied by a constant has the same codes on a grid
  multiplied by that constant, so GPTQ's solved codes survive the fold exactly.

r is measured on the export's own calibration prompts in the model's chat template, the same
prompts the export's observers then calibrate the folded cache on.

    python -m pipeline.mtk_kfold --weights <dir> --prompts <file> --model-type <t> [--report <json>]

It runs in MediaTek's tool environment (export_mtk), where torch and transformers are, on the
downloaded checkpoint after the GPTQ weights are applied and before the config is rewritten in
MediaTek's spelling.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

# Smallest scale: a dimension that never moves would otherwise divide by zero.
MIN_SCALE = 1e-4


@dataclass(frozen=True)
class Layout:
    """Where a family's key and query scaling goes."""

    k_norm: str | None  # attribute and weight-key name of the key norm, None: fold into projections
    q_norm: str | None
    one_plus: bool = False  # the norm multiplies by (1 + w) (Gemma)


LAYOUTS = {
    "qwen3": Layout("k_norm", "q_norm"),
    "gemma3_text": Layout("k_norm", "q_norm", one_plus=True),
    "gemma3": Layout("k_norm", "q_norm", one_plus=True),
    "lfm2": Layout("k_layernorm", "q_layernorm"),
    "llama": Layout(None, None),
}


def layout(model_type: str) -> Layout:
    try:
        return LAYOUTS[model_type]
    except KeyError:
        raise SystemExit(f"no key-scale layout for model_type {model_type!r}") from None


def pair_magnitude(k):
    """|k| per dimension with each RoPE pair (c, c + d/2) replaced by its joint magnitude: (..., d)."""
    import torch

    half = k.shape[-1] // 2
    joint = torch.sqrt(k[..., :half] ** 2 + k[..., half:] ** 2)
    return torch.cat([joint, joint], dim=-1)


def scales(r, per_head: bool):
    """s for one layer from r (kv heads, d): per (head, dimension), or per dimension over heads."""
    if not per_head:
        r = r.amax(dim=0, keepdim=True).expand_as(r)
    return (r / r.max()).clamp(min=MIN_SCALE)


def measure(model, samples, lay: Layout) -> dict[int, object]:
    """r per attention layer: the largest pre-RoPE pair magnitude of each (kv head, dimension)."""
    import torch

    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    found: dict[int, torch.Tensor] = {}
    hooks = []
    for i, layer in enumerate(model.model.layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None:  # LFM2's convolution layers
            continue
        module = getattr(attn, lay.k_norm) if lay.k_norm else attn.k_proj

        def hook(_m, _a, out, i=i):
            k = out.detach().float().reshape(-1, n_kv, head_dim)  # (tokens, kv, d) either way
            cur = pair_magnitude(k).amax(dim=0)
            found[i] = torch.maximum(found[i], cur) if i in found else cur

        hooks.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            for ids in samples:
                model(torch.tensor([ids], device=model.device))
    finally:
        for h in hooks:
            h.remove()
    return found


def fold(state: dict, layer_scales: dict, lay: Layout, n_heads: int, head_dim: int, prefix: str = "model.") -> int:
    """Divide keys and multiply queries by each layer's s, in ``state`` (a checkpoint's tensors).
    Returns how many tensors changed."""
    import torch

    changed = 0
    for i, s in layer_scales.items():
        p = f"{prefix}layers.{i}.self_attn."
        if lay.k_norm:
            dim_s = s[0]  # per dimension: every row of s is the same
            for name, op in ((lay.k_norm, torch.div), (lay.q_norm, torch.mul)):
                key = p + f"{name}.weight"
                w = state[key].float()
                # Kept in fp32: the scales are not bf16 numbers, and rounding the folded key and
                # query norms separately would no longer cancel in q.k. MediaTek's loader takes
                # mixed dtypes (mtk_gptq.apply already writes fp32 linears beside bf16 norms).
                state[key] = op(1 + w, dim_s) - 1 if lay.one_plus else op(w, dim_s)
                changed += 1
        else:
            n_kv = s.shape[0]
            rep = n_heads // n_kv
            k_rows = s.reshape(-1)  # (kv * d): row h * d + c of k_proj
            q_rows = s.repeat_interleave(rep, dim=0).reshape(-1)  # query head h uses kv head h // rep
            for name, rows, op in (("k_proj", k_rows, torch.div), ("q_proj", q_rows, torch.mul)):
                key = p + f"{name}.weight"
                w = state[key]
                if w.shape[0] != rows.numel():
                    raise SystemExit(f"{key} has {w.shape[0]} rows, the scales {rows.numel()}")
                state[key] = op(w.float(), rows[:, None])
                bias = state.get(p + f"{name}.bias")
                if bias is not None:
                    state[p + f"{name}.bias"] = op(bias.float(), rows)
                changed += 1
    return changed


def prompt_samples(tokenizer, prompts_file: Path) -> list[list[int]]:
    """The calibration prompts (one per non-empty line), each as a user turn in the chat template."""
    samples = []
    for line in prompts_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ids = tokenizer.apply_chat_template([{"role": "user", "content": line.strip()}], add_generation_prompt=True)
        samples.append(list(ids["input_ids"] if hasattr(ids, "keys") else ids))
    if not samples:
        raise SystemExit(f"{prompts_file} holds no prompts")
    return samples


def run(weight_dir: Path, prompts_file: Path, model_type: str) -> dict:
    # MediaTek's tool environment carries a torchvision built for another torch, which fails on
    # import ("operator torchvision::nms does not exist", export run 46696568379), and transformers'
    # model code imports torchvision whenever it is installed. A text model never needs it, and a
    # None entry makes transformers find it absent.
    sys.modules.setdefault("torchvision", None)
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM

    from pipeline.mtk_corpus import _tokenizer

    lay = layout(model_type)
    # The corpus builder's loader: transformers 4.57 does not know TokenizersBackend, the class
    # the LFM2.5-2.6B and heretic tokenizer_configs name (MT6989 export runs of 2026-12-02).
    tokenizer, _ = _tokenizer(weight_dir)
    model = AutoModelForCausalLM.from_pretrained(weight_dir, dtype=torch.float32).eval()
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    samples = prompt_samples(tokenizer, prompts_file)
    r = measure(model, samples, lay)
    per_head = lay.k_norm is None
    layer_scales = {i: scales(v, per_head) for i, v in r.items()}
    del model

    files = sorted(weight_dir.glob("*.safetensors"))
    state = {}
    for f in files:
        state.update(load_file(str(f)))
    prefix = "model." if any(k.startswith("model.layers.") for k in state) else ""
    changed = fold(state, layer_scales, lay, cfg.num_attention_heads, head_dim, prefix)
    for f in files:
        f.unlink()
    for index in weight_dir.glob("*.safetensors.index.json"):
        index.unlink()
    save_file(state, str(weight_dir / "model.safetensors"), metadata={"format": "pt"})

    # How much finer each layer's key grid gets: the median dimension's step shrinks by 1/s.
    gains = [float((1 / s).median()) for s in layer_scales.values()]
    return {
        "method": "per-dimension key scales folded into the weights",
        "per_head": per_head,
        "layers": len(layer_scales),
        "tensors": changed,
        "samples": len(samples),
        "median_gain": sorted(gains)[len(gains) // 2],
        "max_gain": max(gains),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="fold per-dimension key scales into an export's checkpoint")
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--prompts", required=True, type=Path)
    ap.add_argument("--model-type", required=True)
    ap.add_argument("--report", type=Path, help="write what was folded here (JSON)")
    args = ap.parse_args()
    result = run(args.weights, args.prompts, args.model_type)
    print(json.dumps(result))
    if args.report:
        args.report.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
