"""Pad the output head so the MT6991 NPU writes every logit where the runner reads it (docs/research finding 55).

On a Dimensity 9400+ (MT6991, libneuron_runtime.8.so) an output wider than 65,535 values comes
back in N = ceil(V / 65535) near-equal bands, the first V mod N one row longer, and the NPU writes
band k at its start rounded down to a multiple of 8. Where a start is not a multiple of 8, that
band's logits land on lower token ids: Qwen3's 151,936-row head shifts by 0/+6/+3 across its
three bands and Gemma 3's 262,144 rows by 0/+5/+2/+7/+4 across five, so both answer in the wrong
tokens. Heads whose bands already start on multiples of 8 come back right (SmolLM2 49,152, one
band; LFM2.5 65,536 = 2 x 32,768; Llama 3 128,256 = 2 x 64,128).

So the head gets zero rows until it splits into equal bands of a multiple of 8: Qwen3 151,944
(3 x 50,648), Gemma 3 262,160 (5 x 52,432). A zero row with a zero bias is a logit of exactly 0,
far under any real top logit, at ids no tokenizer produces (Qwen3's head already has 267 such
rows past its tokenizer). A tied head is written untied first, as mtk_gptq.apply does for GPTQ.
The token embedding gets the same zero rows, which no token id reaches: MediaTek's scripts build
their calibration embedding as nn.Embedding(vocab_size, hidden_size) and load the checkpoint's
table into it (aot_utils/llm_utils/utils.py get_embedding_layer), so it must be as wide as the
config says (MT6991 Gemma 3 export run 46699401234 stopped there), and the runner's embedding
file is then that wide too.

    python -m pipeline.mtk_head --weights <dir> --model-type <t> [--report <json>]

It runs in MediaTek's tool environment (export_mtk), where torch is, before the config is
rewritten in MediaTek's spelling; MediaTek's modeling files size the head from config.json's
vocab_size (modeling_common.py: nn.Linear(hidden_size, vocab_size)).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# The widest band the MT6991 NPU writes, and the alignment of where it writes one (finding 55).
BAND_ROWS = 65535
ALIGN = 8


def bands(rows: int, band_rows: int = BAND_ROWS) -> int:
    return -(-rows // band_rows)


def band_starts(rows: int, band_rows: int = BAND_ROWS) -> list[int]:
    """Where each band of a ``rows``-wide output starts: N near-equal bands, the first rows mod N
    one row longer."""
    n = bands(rows, band_rows)
    starts, start = [], 0
    for k in range(n):
        starts.append(start)
        start += rows // n + (1 if k < rows % n else 0)
    return starts


def aligned(rows: int, band_rows: int = BAND_ROWS, align: int = ALIGN) -> bool:
    """Whether every band of a ``rows``-wide output starts on a multiple of ``align``."""
    return all(start % align == 0 for start in band_starts(rows, band_rows))


def padded_rows(rows: int, band_rows: int = BAND_ROWS, align: int = ALIGN) -> int:
    """``rows`` if its bands already start on multiples of ``align``, else the smallest width that
    splits into N equal bands of a multiple of ``align`` (N growing if the padding crosses into
    another band). Equal bands rather than the narrowest aligned width (Qwen3: 151,943, the last
    band a row short) because they leave nothing to the NPU's rule for uneven splits, which was
    measured on two heads only."""
    width = rows
    while not aligned(width, band_rows, align):
        step = bands(width, band_rows) * align
        width = -(-width // step) * step
        if width > 2 * rows:
            raise ValueError(f"no {align}-aligned split of {rows} rows into bands of at most {band_rows}")
    return width


def pad(weight_dir: Path, model_type: str) -> dict:
    import torch
    from safetensors.torch import load_file, save_file

    from pipeline import mtk_gptq

    config_path = weight_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    text = config.get("text_config") or config
    vocab = int(text["vocab_size"])
    width = padded_rows(vocab, BAND_ROWS, ALIGN)
    report = {"vocab_size": vocab, "head_rows": width, "padded": width - vocab}
    if width == vocab:
        return report

    files = sorted(weight_dir.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"{weight_dir} holds no .safetensors")
    state = {}
    for f in files:
        state.update(load_file(str(f)))
    head_key = mtk_gptq.HEAD_KEYS.get(model_type, "lm_head.weight")
    embed_key = next((k for k in state if k.endswith("embed_tokens.weight")), None)
    # A tied head becomes its own tensor and the config says so, or MediaTek's loader would read
    # the unpadded embedding as the head (modeling_common.py load_weights: tie_word_embeddings
    # takes embed_tokens.weight). Some tied checkpoints store lm_head.weight as well (Qwen3-0.6B).
    no_head = head_key not in state
    if no_head:
        if embed_key is None:
            raise SystemExit(f"{weight_dir} has neither {head_key} nor an embed_tokens.weight")
        state[head_key] = state[embed_key].clone()
    if no_head or any(text.get(k) or config.get(k) for k in mtk_gptq.UNTIE):
        config.update(mtk_gptq.UNTIE)
        if config is not text:
            text.update(mtk_gptq.UNTIE)
        report["untied"] = True
    head = state[head_key]
    if head.shape[0] != vocab:
        raise SystemExit(f"{head_key} has {head.shape[0]} rows, config.json's vocab_size is {vocab}")
    state[head_key] = torch.cat([head, head.new_zeros(width - vocab, head.shape[1])]).contiguous()
    if embed_key is not None:
        embed = state[embed_key]
        state[embed_key] = torch.cat([embed, embed.new_zeros(width - vocab, embed.shape[1])]).contiguous()
    bias_key = head_key.removesuffix("weight") + "bias"
    if bias_key in state:
        bias = state[bias_key]
        state[bias_key] = torch.cat([bias, bias.new_zeros(width - vocab)]).contiguous()

    for f in files:
        f.unlink()
    for index in weight_dir.glob("*.safetensors.index.json"):
        index.unlink()
    save_file(state, str(weight_dir / "model.safetensors"), metadata={"format": "pt"})
    text["vocab_size"] = width
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="pad an export's output head to bands the MT6991 NPU writes in place")
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--model-type", required=True)
    ap.add_argument("--report", type=Path, help="write what was padded here (JSON)")
    args = ap.parse_args()
    result = pad(args.weights, args.model_type)
    print(json.dumps(result))
    if args.report:
        args.report.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
