"""Export one HF model to MediaTek NeuroPilot .pte chunks for one Dimensity chip.

Drives ExecuTorch 1.4.0's examples/mediatek LLM scripts, which are not in the executorch
wheel (the workflow fetches them from the ExecuTorch source at EXECUTORCH_COMMIT), in a
separate Python 3.10 environment holding MediaTek's mtk_converter and mtk_neuron from the
NeuroPilot Express SDK. The script quantizes the model (A16W4), cuts it into chunks of equal
layer counts, and compiles a prompt graph and a one-token generation graph per chunk for the
chip. Produces, under ``out_dir``:

    tokenizer.json | tokenizer.model, LICENSE…, NOTICE   (repo root, shared with other backends)
    mtk/<soc>/<name>-neuropilot-a16w4-<window>-chunk<i>of<n>.pte
    mtk/<soc>/<name>-neuropilot-embedding-fp32.bin       (token embedding table the runner reads)
    mtk/<soc>/config.json                                (includes MediaTek runner settings)
    mtk/<soc>/export-report-<window>.json

These run on MediaTek's LLM runner (examples/mediatek/executor_runner), not on ExecuTorch's
generic TextLLMRunner. There is no host runtime for NeuroPilot binaries, so the check after
export is structural: every chunk loads, carries both graphs, and delegates to NeuropilotBackend.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from pipeline import eligibility, families, gate, hub, manifest, mtk_corpus, naming, settings
from pipeline.exporting import (
    RESERVE_BYTES,
    ExportError,
    MemorySampler,
    SkipExport,
    children_peak_rss,
    contains,
    copy_side_files,
    host_budget,
    host_info,
    report_file,
    sha256,
    source_report,
)

BACKEND = "mtk"
DELEGATE = b"NeuropilotBackend"
# examples/mediatek/model_export_scripts/*.py --platform
SOC_PLATFORMS = {"MT6989": "DX3", "MT6991": "DX4"}
# backends/mediatek/quantizer/qconfig.py Precision. A16W8 is the one measured against A16W4:
# KL to fp32 0.0068 against 0.75 on LFM2.5-1.2B at 4k (docs/research finding 35).
PRECISIONS = frozenset({"A16W16", "A16W8", "A16W4", "A8W8", "A8W4"})
SOC_NAMES = {"MT6989": "Dimensity 9300", "MT6991": "Dimensity 9400"}
# IO types of the graphs these scripts export, as ExecuTorch's run_qwen2_sample.sh and
# run_qwen3_sample.sh pass them to the runner.
RUNNER_IO_TYPES = {
    "input_type": "fp32",
    "output_type": "fp32",
    "cache_type": "fp32",
    "mask_type": "fp32",
    "rot_emb_type": "fp32",
}
# calibration_bytes: the calibration tensors times this (their Arrow copy and the rest that
# grows with them), plus WEIGHT_BYTES_PER_PARAM for the weights held throughout. Solved from
# the peak RAM + swap in use each run reported, during "Preparing Model Calibration Inputs":
#
#   Qwen3-0.6B, MT6989, 512, 9 prompts, run 34760462220: 29,592,731,648 B -> 2.37
#   LFM2.5-1.2B, MT6991, 512, 9 prompts, 2026-09-13:     18,383,785,984 B -> 3.76
#
# The factor is not the same across families and one point was never a calibration, so this
# takes the worse of the two and rounds up. Erring low is the expensive direction: the
# trimming loop below only trims until the *estimate* fits, so an estimate that is 1.6x low
# walks the export into an OOM that takes the runner down with it instead of dropping a
# prompt. That is what happened at a 2048 window on the 16.8 GB runner, which this value
# would now refuse up front.
CALIBRATION_OVERHEAD = 3.8
# On top of the prepared calibration inputs, the same filesystem carries the source
# checkpoint, the chunk outputs, the toolchain wheels and the Hub cache. Not the swap file:
# prepare-host.sh writes it before the export starts, so the free space the gate reads has
# already had it taken out. pick_runner, which runs before any of that exists, does subtract
# it. Measured on the 512 runs: a 2.4 GB checkpoint, 1.2 GB of chunks, a few GB of wheels.
DISK_MARGIN_BYTES = 26 * 1024**3
# A window is only given to a runner it fits with room to spare. Exactly filling RAM means
# swapping through the whole calibration, which turns an export into something that times
# out rather than something that fails, and the next tier up is cheaper than finding out.
RUNNER_HEADROOM = 0.85
# model_export_scripts/qwen.py:454-480 keeps the whole checkpoint as a state_dict (16-bit as
# published) and builds every chunk from it in fp32: 2 + 4 bytes per parameter.
WEIGHT_BYTES_PER_PARAM = 6
# third_party/executorch/patches/mediatek-calibration-as-arrays.patch: without it the
# calibration reads every prepared row back as nested Python lists, ~35 min per prompt on
# the hosted runner (docs/research, finding 17).
PATCH_MARKER = 'cal_dataset = cal_dataset.with_format("numpy")'
# calibration_bytes sizes one prompt's steps; without this the scripts buffer every prompt.
WRITER_MARKER = "writer_batch_size=1,"
# mediatek-rope-theta.patch: the configs keep rope_theta (and Llama 3's frequency scaling),
# which get_master_rot_emb otherwise replaces with 10000 (docs/research, finding 37).
ROPE_MARKER = 'self.rope_theta = float(kwargs.pop("rope_theta", 10000.0) or 10000.0)'
ROPE_CONFIGS = {"qwen.py": "configuration_qwen.py", "llama.py": "configuration_llama.py"}
# mediatek-gemma.patch: Gemma 3's chunk takes the sliding layers' RoPE table as an input of its
# own, and gemma.py builds and feeds it. Unpatched, the graph gives every layer one table
# (fp32 gate 6/11 or 5/11, docs/research finding 46) while runner_settings names two.
GEMMA_PATCH = "patches/mediatek-gemma.patch"
GEMMA3_MARKERS = {
    "models/llm_models/modeling_gemma.py": (
        "def forward(self, inputs_embeds, global_mask, local_mask, pos_emb, pos_emb_local, *cache):"
    ),
    "model_export_scripts/gemma.py": "def local_rot_emb(config):",
}
# third_party/executorch/patches/mediatek-lfm2.patch and mediatek-streaming-calibration.patch:
# every script calibrates every chunk in one streaming pass over the long-context corpus
# (pipeline/mtk_corpus.py) and keeps no step, so the Arrow round trip and the arrays patch do not
# apply. MediaTek's own nine short prompts left llama.py, qwen.py and gemma.py's 16-bit
# activation ranges at what sixty-token prompts reach: on a Galaxy Tab S10 Ultra SmolLM2-360M at
# 4k found 2 of 12 needles that fp32 and its own 4-bit weights with the 8-bit cache find 12 of
# 12, while LFM2.5-1.2B, calibrated on the corpus, found 12 of 12 (docs/research finding 61).
STREAMING_MARKER = "def calibrate_streaming("
STREAMING_SCRIPTS = frozenset({"lfm2.py", "llama.py", "qwen.py", "gemma.py"})
# The same patch gives each LFM2 conv layer its own two-position state instead of a
# window-sized K and V it carried only to hide that state in (62% of the cache on the 1.2B),
# plus two padding inputs that keep the runner's pads out of the conv (docs/research, finding
# 36). States go in layer order, one per conv layer, a K and a V per attention layer. MediaTek's
# stock runner cannot load that; the one in the openweights app tells caches from states by
# shape. The runner block records which layout a file has, so a host can tell before loading.
# The script imports the padding inputs from the model file that defines the new layout.
PER_LAYER_STATE_MARKER = "from models.llm_models.modeling_lfm2 import conv_inputs"
PER_LAYER_STATE_SCRIPTS = frozenset({"lfm2.py"})
# third_party/executorch/patches/mediatek-kv8.patch: with MTK_KV_BITS=8 every script builds its
# quantizer through aot_utils/llm_utils/kv8.py, which keeps each attention layer's cache in 8 bits
# (one int8 scale shared by the cache input, the new keys or values and their cat, as Qualcomm's
# 16a4w recipes do with annotate_kv_8bit) and makes the cache inputs and outputs int8 tensors, so a
# runner holds the cache in a quarter of the memory. Each chunk's scales land in kv-quant-<i>.json.
KV8_MARKER = "quantizer = kv8.quantizer(precision)"
# third_party/executorch/patches/mediatek-skip-dim-order.patch: MTK_SKIP_DIM_ORDER=1 lowers
# without dim-order ops, so the prompt graph is one delegate per chunk (finding 52). The
# workflow sets it by default: on a Galaxy Tab S10 Ultra (MT6989, Android 14) Qwen3-0.6B 2k
# split per layer aborts at load (APU buffer import), and in one delegate per chunk loads in
# 1.3 s with 0.72 GB of NPU memory, prefills at 659 tok/s and answers the needle (finding 60).
SKIP_DIM_ORDER_MARKER = 'skip_dim_order = os.environ.get("MTK_SKIP_DIM_ORDER") == "1"'
KV8_SCRIPTS = ("qwen.py", "llama.py", "gemma.py", "lfm2.py")


def state_layout(script: str) -> str:
    return "per-layer" if script in PER_LAYER_STATE_SCRIPTS else "uniform"


# What streaming calibration holds: the checkpoint (2 bytes per parameter), the fp32 chunks (4)
# and every chunk's prepared graph (4); per step the whole cache a few times over (the input,
# the chunks' outputs, their concatenation and its clone) and one block's attention scores.
# Measured on the 1.2B at 512 on the host it was written on: 9.1 GB against 11.9 estimated.
STREAMING_WEIGHT_BYTES_PER_PARAM = 10
STREAMING_CACHE_COPIES = 4
# Lowering peaks above calibration on every export measured so far, at a peak_in_use_bytes of
# 18.4 GB for the 1.2B and 38.8 GB for the 2.6B (the published 512 export reports), 15.7 and
# 14.4 bytes per parameter, and 17.8 GB for the 1.2B at 4k, so it does not grow with the window.
LOWERING_BYTES_PER_PARAM = 16
REPO_ROOT = Path(__file__).resolve().parents[1]
# On Modal (mtk.runner_tiers "modal"), the cores and Sandbox minutes a window gets: (largest
# window, physical cores, minutes). Streaming calibration runs a corpus that fills the window
# through the model twice, so the time and not the memory grows with the window: the 16k
# 8-chunk LFM2.5-1.2B build took 3,235 s on 8 physical cores (16 vCPUs, finding 39), and a
# 32k calibration runs twice the tokens over twice the cache. The minutes stay inside the 360 a
# GitHub-hosted job may wait, so the long windows get more cores instead.
MODAL_SHAPES = ((4096, 8, 240), (16384, 32, 330), (32768, 64, 330))
# The smallest Sandbox: lowering and MediaTek's compiler service on top of the estimate.
MODAL_FLOOR_BYTES = 16 * 2**30
# From this window up, a hybrid is cut so no chunk holds two attention layers (finding 39).
ONE_ATTENTION_PER_CHUNK_FROM = 16384
TOOL_PACKAGES = ("executorch", "torch", "torchao", "transformers", "mtk_converter", "mtk-neuron")

_LOAD_PROGRAM = """
import json, sys
from executorch.runtime import Runtime
names = sorted(Runtime.get().load_program(sys.argv[1]).method_names)
calls = None
try:  # delegate calls per method from the flatbuffer (pipeline/smoke.py delegates): telemetry only
    from executorch.exir._serialize._program import deserialize_pte_binary
    from executorch.exir.schema import DelegateCall
    parsed = deserialize_pte_binary(open(sys.argv[1], "rb").read())
    program = getattr(parsed, "program", parsed)
    calls = {
        plan.name: sum(1 for c in plan.chains for i in c.instructions if isinstance(i.instr_args, DelegateCall))
        for plan in program.execution_plan
    }
except Exception as error:
    print(f"delegate count unavailable: {error}", file=sys.stderr)
print(json.dumps({"methods": names, "delegate_calls": calls}))
"""
_VERSIONS = """
import json, re, sys
from importlib import metadata
norm = lambda name: re.sub(r"[-_.]+", "-", name).lower()
installed = {norm(d.metadata["Name"]): d.version for d in metadata.distributions()}
print(json.dumps({name: installed.get(norm(name)) for name in sys.argv[1:]}))
"""


def export_command(
    tool_python: str,
    plan: families.MtkPlan,
    recipe: settings.MtkRecipe,
    soc: str,
    config_path: Path,
    dataset: str | None = None,
) -> list[str]:
    window = recipe.cache_size
    return [
        tool_python,
        f"model_export_scripts/{plan.script}",
        str(config_path),
        "--precision",
        recipe.precision,
        "--num_chunks",
        str(plan.num_chunks),
        "--dataset",
        dataset or recipe.calibration,
        "--response_cap",
        str(recipe.response_cap),
        # A .jsonl corpus is already rendered in the model's own chat template.
        *(
            []
            if (dataset or "").endswith(".jsonl")
            else ["--preformatter", f"aot_utils/llm_utils/preformatter_templates/{plan.preformatter}"]
        ),
        "-shapes",
        f"{recipe.prompt_tokens}t{window}c",
        f"1t{window}c",
        "--platform",
        SOC_PLATFORMS[soc],
    ]


def streaming_bytes(config: dict, recipe: settings.MtkRecipe, params: int) -> int:
    """Estimated peak of RAM + swap in use for lfm2.py's streaming calibration or for the
    lowering after it, whichever is higher.

    Nothing is kept per step, so the window enters once, as the cache every step carries and
    one prompt block's attention scores over it, and the corpus size does not enter at all.
    """
    c = families.text_config(config)
    n_heads = int(c["num_attention_heads"])
    head_dim = int(c.get("head_dim") or int(c["hidden_size"]) // n_heads)
    kv_per_token = int(c["num_hidden_layers"]) * 2 * int(c.get("num_key_value_heads") or n_heads) * head_dim * 4
    window = recipe.cache_size
    cache = kv_per_token * window * STREAMING_CACHE_COPIES
    scores = 3 * n_heads * recipe.prompt_tokens * (window + recipe.prompt_tokens) * 4
    calibrate = params * STREAMING_WEIGHT_BYTES_PER_PARAM + cache + scores
    return max(calibrate, params * LOWERING_BYTES_PER_PARAM)


def calibration_bytes(
    config: dict, recipe: settings.MtkRecipe, prompts: int, params: int, *, streaming: bool = False
) -> int:
    """Estimated peak of RAM + swap in use while MediaTek's script prepares calibration inputs,
    the export's peak (docs/research, findings 15, 23, 25).

    model_export_scripts/*.py prepare_model_inputs returns one row per prompt holding the
    fp32 KV cache of every layer, at the full cache size, for the prompt step and each
    generated token up to response_cap. The patched scripts pass writer_batch_size=1, so
    datasets.map keeps **one** of those rows in memory and the finished Arrow file is
    memory mapped, which takes the prompt count out of the peak entirely: it is one prompt's
    steps plus the weights, whatever the corpus size. Before that it was every prompt at
    once, which is what held the window at 512.

    [prompts] no longer changes the answer and is kept so callers and the report read the
    same way; it is asserted against rather than multiplied in. With ``streaming`` (lfm2.py)
    the estimate is streaming_bytes instead.
    """
    if streaming:
        return streaming_bytes(config, recipe, params)
    c = families.text_config(config)
    n_heads = int(c["num_attention_heads"])
    head_dim = int(c.get("head_dim") or int(c["hidden_size"]) // n_heads)
    kv_per_token = int(c["num_hidden_layers"]) * 2 * int(c.get("num_key_value_heads") or n_heads) * head_dim * 4
    steps = 1 + recipe.response_cap
    tensors = steps * kv_per_token * recipe.cache_size
    return int(tensors * CALIBRATION_OVERHEAD) + params * WEIGHT_BYTES_PER_PARAM


def calibration_disk_bytes(config: dict, recipe: settings.MtkRecipe, prompts: int, *, streaming: bool = False) -> int:
    """Bytes the prepared calibration inputs occupy on disk.

    writer_batch_size=1 keeps one prompt in memory, which is what makes a 32k window
    possible, but the rows still all land in the Arrow cache datasets.map writes and are
    read back once per chunk. So the volume did not go away, it moved: every prompt's every
    step, each holding a full fp32 cache at the window. At 32k that is 193 GB for the 1.2B
    and 362 GB for the 2.6B, which is more than the 160 GB a blacksmith-8vcpu runner has.

    Not padded for the checkpoint, the outputs or the swap file: the caller adds those,
    because it knows the sizes and this does not.
    """
    if streaming:
        return 0  # lfm2.py keeps no step, so nothing goes to the Arrow cache
    c = families.text_config(config)
    n_heads = int(c["num_attention_heads"])
    head_dim = int(c.get("head_dim") or int(c["hidden_size"]) // n_heads)
    kv_per_token = int(c["num_hidden_layers"]) * 2 * int(c.get("num_key_value_heads") or n_heads) * head_dim * 4
    return prompts * (1 + recipe.response_cap) * kv_per_token * recipe.cache_size


def pick_runner(
    config: dict,
    recipe: settings.MtkRecipe,
    prompts: int,
    params: int,
    *,
    streaming: bool = False,
) -> settings.RunnerTier | None:
    """The smallest configured runner that can build this window, or None if none can.

    Two limits bind and they bind differently, which is why this is not a constant. Memory
    is one prompt's calibration steps, so it grows with the window and the model. Disk is
    *every* prompt's, because writer_batch_size=1 moved the rest to the Arrow cache. The
    1.2B at 16k wants more memory than the smallest tier has; the 2.6B at 32k wants more
    disk than the middle tier's swap leaves it.

    Memory is asked for twice. A calibration that fits in RAM runs at the speed of the
    forwards; one that fits only with swap reads a multi-gigabyte tensor back through the
    pager on every step, which is the difference between an export that takes an hour and
    one that takes the timeout. So a tier that holds the peak in RAM is preferred, and swap
    is only spent when no tier can, which today is the 2.6B at 32k and nothing else.

    With ``streaming`` (lfm2.py) neither grows much with the window and the time does, so a
    tier is also held to its max_window: a 32k calibration runs a quarter of a million tokens
    through the model twice, and the cores decide whether that fits the job limit.
    """
    need_ram = calibration_bytes(config, recipe, prompts, params, streaming=streaming)
    need_disk = calibration_disk_bytes(config, recipe, prompts, streaming=streaming) + DISK_MARGIN_BYTES

    def carries(tier: settings.RunnerTier, *, with_swap: bool) -> bool:
        swap = tier.swap_gib * 1024**3
        ram = tier.ram_bytes + (swap if with_swap else 0) - RESERVE_BYTES
        fast_enough = not streaming or tier.max_window is None or recipe.cache_size <= tier.max_window
        return need_ram <= ram * RUNNER_HEADROOM and need_disk <= tier.disk_bytes - swap and fast_enough

    for tier in recipe.runner_tiers:
        if carries(tier, with_swap=False):
            return tier
    # Past every tier's RAM, the tier with the most RAM pages the least, so swap is tried
    # largest first. Smallest first sent Qwen2.5-3B at 32k (about 110 GB) to the 64 GB tier,
    # which carries it only by paging half of every calibration step.
    for tier in reversed(recipe.runner_tiers):
        if carries(tier, with_swap=True):
            return tier
    return None


def modal_shape(window: int) -> tuple[int, int] | None:
    """Physical cores and Sandbox minutes for a window on Modal (MODAL_SHAPES), or None past them."""
    for largest, cores, minutes in MODAL_SHAPES:
        if window <= largest:
            return cores, minutes
    return None


def absolute_tool(tool_python: str) -> str:
    """The tool python as a path that holds from any working directory; a bare command name is
    left to PATH. Made absolute without following links: a virtualenv's bin/python links to the
    base interpreter, and Python finds the venv from the path it was started by, so the resolved
    path runs without MediaTek's wheels ("mtk_converter is None", RunPod 2026-11-19 and the first
    Blacksmith run of this branch)."""
    return os.path.abspath(tool_python) if os.sep in tool_python else tool_python


def absolute_inputs(
    out_dir: Path, work_dir: Path, examples_dir: Path, tool_python: str
) -> tuple[Path, Path, Path, str]:
    """run()'s paths, made absolute before anything else: every subprocess it starts runs from
    another directory (pipeline.mtk_corpus from the repo, the export script from the run's own
    copy of the scripts), where a caller's relative path means something else (codex review of
    #30)."""
    return out_dir.resolve(), work_dir.resolve(), examples_dir.resolve(), absolute_tool(tool_python)


def script_paths(tool_python: str, weight_dir: Path) -> tuple[str, Path]:
    """The tool python and the weights' config.json as the script needs them: absolute, because
    it runs in the run's own copy of the scripts (private_examples), where a relative --work or
    tool path would point into that copy."""
    return absolute_tool(tool_python), (weight_dir / "config.json").resolve()


def private_examples(examples_dir: Path, work_dir: Path) -> Path:
    """A copy of examples/mediatek (31 MB) in this run's work folder, to run the script in.

    The scripts write their chunks to pte/<exp> under the working directory, and <exp>
    (utils.get_exp_name) names the weights, precision and chunk count but not the window, so
    two windows of one model shared the folder, and each run deletes it when done. On one host
    (an EC2 box, 2026-11-09; CI gives every job its own runner) Gemma 3's 8k run finished
    first and took the 16k run's chunk 0 with it. Its own copy keeps a run's chunks its own,
    and goes with the work folder.
    """
    run_dir = (work_dir / "mediatek").resolve()
    source = examples_dir.resolve()
    # The copy is deleted and rebuilt below, so it may neither be the scripts nor hold them, nor
    # sit inside them (codex review of #30, round five: --examples <work>/mediatek deleted them).
    if run_dir == source or source.is_relative_to(run_dir) or run_dir.is_relative_to(source):
        raise ExportError(f"--examples {source} overlaps the run's own copy at {run_dir}; keep it outside --work")
    shutil.rmtree(run_dir, ignore_errors=True)
    shutil.copytree(examples_dir, run_dir, symlinks=True, ignore=shutil.ignore_patterns("pte", "__pycache__"))
    return run_dir


def exp_name(weight_dir: Path, precision: str, chunks: int) -> str:
    """The name the scripts give the output folder and files (utils.get_exp_name)."""
    return f"{weight_dir.name}_{precision}_{chunks}_chunks"


def method_names(exp: str, recipe: settings.MtkRecipe, chunk: int) -> list[str]:
    window = recipe.cache_size
    return sorted(f"{exp}_{shape}_{chunk}" for shape in (f"{recipe.prompt_tokens}t{window}c", f"1t{window}c"))


def runner_settings(config: dict, recipe: settings.MtkRecipe, bos: int | None, eos: list[int]) -> dict:
    """Flags for MediaTek's mtk_llama_executor_runner (file names are added by the caller)."""
    c = families.text_config(config)
    n_heads = int(c["num_attention_heads"])
    eos_token = c.get("eos_token_id")
    if isinstance(eos_token, list):
        eos_token = eos_token[0] if eos_token else None
    return {
        "prompt_token_batch_size": recipe.prompt_tokens,
        "cache_size": recipe.cache_size,
        "hidden_size": int(c["hidden_size"]),
        "num_head": n_heads,
        "num_layer": int(c["num_hidden_layers"]),
        "head_dim": int(c.get("head_dim") or int(c["hidden_size"]) // n_heads),
        "max_token_length": int(c["max_position_embeddings"]),
        "rot_emb_base": families.rope_theta(c),
        **RUNNER_IO_TYPES,
        "vocab_size": int(c["vocab_size"]),
        "bos_token": bos if bos is not None else c.get("bos_token_id"),
        "eos_token": eos_token if eos_token is not None else (eos[0] if eos else None),
        "eos_tokens": eos,
        "tokenizer_type": "hf",
        **gemma3_runner_settings(config),
        **llama3_rope_settings(c),
    }


def llama3_rope_settings(c: dict) -> dict:
    """Llama 3's RoPE frequency scaling, for a runner that builds the rotary table itself.

    The export calibrates with it (mediatek-rope-theta.patch), but rot_emb_base alone gives a
    runner the plain table. On a Dimensity 9300+ the published Llama-3.2-1B (W4 A16 KV8, 2k)
    answers the 1.3k-token needle with the scaled table and refuses it with the plain one
    (docs/research finding 58); fp32 on the host answers with either. Named as the runner flags
    that apply it (--rope_llama3_factor, _low, _high, _orig)."""
    scaling = families.rope_scaling(c)
    if not scaling or (scaling.get("rope_type") or scaling.get("type")) != "llama3":
        return {}
    return {
        "rope_llama3_factor": float(scaling["factor"]),
        "rope_llama3_low": float(scaling.get("low_freq_factor", 1.0)),
        "rope_llama3_high": float(scaling.get("high_freq_factor", 4.0)),
        "rope_llama3_orig": int(scaling["original_max_position_embeddings"]),
    }


def gemma3_runner_settings(config: dict) -> dict:
    """What a runner needs beyond the flags above to drive a Gemma 3 graph.

    ``window_size``: the sliding layers' window, for the second mask the graph takes after the
    global one (mtk_llama_executor_runner --window_size, MaskBuilder::enableSlidingWindow).
    ``rot_emb_local_base``: the base of the second RoPE table, the input that follows the
    global one in a graph built with mediatek-gemma.patch. ``rot_emb_base`` stays the global
    layers' (rope_theta). Neither MediaTek's stock runner nor any shipped app feeds that second
    table yet; one that does not cannot run these files correctly.
    """
    mtk = families.mtk_model_config(config)
    if mtk.get("model_type") != "gemma3":
        return {}
    return {
        "window_size": int(mtk["sliding_window_attention_size"]),
        "rot_emb_local_base": float(mtk["rope_local_base_freq"]),
        "rot_emb_inputs": ["global", "local"],
    }


def structural_check(tool_python: str, chunks: list[Path], exp: str, recipe: settings.MtkRecipe) -> dict:
    problems = []
    methods = {}
    delegate_calls = {}
    for i, pte in enumerate(chunks):
        result = subprocess.run([tool_python, "-c", _LOAD_PROGRAM, str(pte)], capture_output=True, text=True)
        if result.returncode != 0:
            problems.append(f"{pte.name} did not load: {result.stderr.strip()[-500:]}")
            continue
        found = json.loads(result.stdout.strip().splitlines()[-1])
        methods[pte.name] = found["methods"]
        # How many NeuroPilot delegates each method runs: one per chunk unless the partitioner
        # split the graph (finding 52: one per layer in every prompt graph, each importing its
        # own buffers into the APU).
        if found.get("delegate_calls") is not None:
            delegate_calls[pte.name] = found["delegate_calls"]
        wanted = method_names(exp, recipe, i)
        if found["methods"] != wanted:
            problems.append(f"{pte.name} has methods {found['methods']}, expected {wanted}")
        if not contains(pte, DELEGATE):
            problems.append(f"{pte.name} has no NeuropilotBackend delegate")
    return {
        "kind": "structural",
        "passed": not problems,
        "problems": problems,
        "methods": methods,
        "delegate_calls": delegate_calls,
    }


_NEURON_LIB = (
    "import mtk_neuron, os; print(os.path.join(os.path.dirname(os.path.realpath(mtk_neuron.__file__)), 'lib'))"
)


def tool_env(tool_python: str, base: dict[str, str]) -> dict[str, str]:
    """Environment for MediaTek's export script: mtk_neuron's own lib/ on the loader path.

    mtk_neuron 8.2.23 ctypes-loads lib/libextract_shared.so, which needs libc++.so.1 by name
    and has no RPATH; the wheel ships that libc++ in the same lib/ folder, where the loader
    only looks if LD_LIBRARY_PATH says so when the process starts (docs/research, finding 21).
    """
    result = subprocess.run([tool_python, "-c", _NEURON_LIB], capture_output=True, text=True)
    if result.returncode != 0:
        raise ExportError(f"cannot locate mtk_neuron in the MediaTek tool environment:\n{result.stderr[-2000:]}")
    neuron_lib = result.stdout.strip().splitlines()[-1]
    paths = [neuron_lib] + [p for p in base.get("LD_LIBRARY_PATH", "").split(":") if p]
    return {**base, "LD_LIBRARY_PATH": ":".join(paths), "PYTHONUNBUFFERED": "1"}


def tool_versions(tool_python: str) -> dict:
    result = subprocess.run([tool_python, "-c", _VERSIONS, *TOOL_PACKAGES], capture_output=True, text=True)
    if result.returncode != 0:
        raise ExportError(f"MediaTek tool environment is broken:\n{result.stderr[-2000:]}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def kv_bits() -> int | None:
    """MTK_KV_BITS: 8 for an int8 KV cache (mediatek-kv8.patch), empty for the recipe's own."""
    value = (os.environ.get("MTK_KV_BITS") or "").strip()
    if not value:
        return None
    if value != "8":
        raise ExportError(f"MTK_KV_BITS={value!r}: only 8 is supported")
    return 8


def weights_label(precision: str, kv: int | None, gptq: bool) -> str:
    """What the chunk file names say about the recipe: A16W4, A16W4KV8, A16W4KV8-GPTQ."""
    return f"{precision}{f'KV{kv}' if kv else ''}{'-GPTQ' if gptq else ''}"


def read_kv_quant(pte_dir: Path, chunks: int) -> list[dict]:
    """Every chunk's int8 cache inputs and outputs and their scales (kv8.write), in chunk order."""
    found = []
    for i in range(chunks):
        path = pte_dir / f"kv-quant-{i}.json"
        if not path.is_file():
            raise ExportError(f"MTK_KV_BITS=8 but the export wrote no {path.name} in {pte_dir}")
        entry = json.loads(path.read_text(encoding="utf-8"))
        if not entry.get("inputs") or len(entry["inputs"]) != len(entry.get("outputs") or []):
            raise ExportError(
                f"{path.name} has {len(entry.get('inputs') or [])} cache inputs and "
                f"{len(entry.get('outputs') or [])} cache outputs"
            )
        found.append({"chunk": i, "inputs": entry["inputs"], "outputs": entry["outputs"]})
    return found


def apply_gptq(
    tool_python: str, codes_dir: Path, weight_dir: Path, model_type: str, revision: str, work_dir: Path
) -> dict:
    """Put the solved weights (pipeline/mtk_gptq.py, MTK_WEIGHTS_FROM) in place of the downloaded
    ones, in MediaTek's tool environment where torch is. Refuses codes solved from another
    revision: they would be another model's weights."""
    meta_file = codes_dir / "mtk-gptq.json"
    if not meta_file.is_file():
        raise ExportError(f"MTK_WEIGHTS_FROM={codes_dir} holds no mtk-gptq.json")
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if meta.get("revision") != revision:
        raise ExportError(
            f"the codes in {codes_dir} were solved from revision {meta.get('revision')}, this export is {revision}"
        )
    return tool_module(
        tool_python, ["pipeline.mtk_gptq", "apply", "--codes", str(codes_dir), "--weights", str(weight_dir),
                      "--model-type", model_type], work_dir / "gptq-applied.json",
    )  # fmt: skip


def tool_module(tool_python: str, module_args: list[str], report: Path) -> dict:
    """Run one of this package's modules in MediaTek's tool environment, where torch and
    transformers are, and return the JSON it writes to ``report``."""
    env = tool_env(tool_python, dict(os.environ))
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT), env.get("PYTHONPATH")) if p)
    subprocess.run([tool_python, "-m", *module_args, "--report", str(report)], check=True, cwd=REPO_ROOT, env=env)
    return json.loads(report.read_text(encoding="utf-8"))


def run(
    model_id: str,
    revision: str,
    soc: str,
    out_dir: Path,
    work_dir: Path,
    tool_python: str,
    examples_dir: Path,
    keep_work: bool = False,
    context: int | None = None,
) -> dict:
    out_dir, work_dir, examples_dir, tool_python = absolute_inputs(out_dir, work_dir, examples_dir, tool_python)
    cfg = settings.load()
    recipe = cfg.mtk
    if soc not in SOC_PLATFORMS:
        raise ExportError(f"unknown MediaTek chip {soc!r}; ExecuTorch's scripts know {sorted(SOC_PLATFORMS)}")
    precision = os.environ.get("MTK_PRECISION") or recipe.precision
    if precision not in PRECISIONS:
        raise ExportError(f"unknown NeuroPilot precision {precision!r}, expected one of {sorted(PRECISIONS)}")
    recipe = dataclasses.replace(recipe, precision=precision)
    kv = kv_bits()
    weights_from = os.environ.get("MTK_WEIGHTS_FROM") or None
    label = weights_label(precision, kv, bool(weights_from))
    # The prompt graph's batch sets the size of its attention scores, which grow with the
    # window (heads x batch x window per layer), so a smaller batch is a memory lever with a
    # prefill cost; overridable to measure both.
    prompt_tokens = int(os.environ.get("MTK_PROMPT_TOKENS") or recipe.prompt_tokens)
    if prompt_tokens < 1:
        raise ExportError(f"MTK_PROMPT_TOKENS must be positive, got {prompt_tokens}")
    recipe = dataclasses.replace(recipe, prompt_tokens=prompt_tokens)
    if context is not None:
        if context < recipe.prompt_tokens:
            raise ExportError(f"--context {context} is below the prompt length {recipe.prompt_tokens}")
        recipe = dataclasses.replace(recipe, cache_size=context)
    if not (examples_dir / "model_export_scripts").is_dir():
        raise ExportError(f"{examples_dir} is not ExecuTorch's examples/mediatek")
    source = hub.fetch(model_id, revision)
    verdict = eligibility.evaluate(source, cfg)
    if verdict.reasons:
        raise ExportError(f"{model_id} is not eligible: {'; '.join(verdict.reasons)}")
    if verdict.backends[BACKEND] is not None:
        raise ExportError(f"{model_id} cannot be exported to {BACKEND}: {verdict.backends[BACKEND]}")
    family = families.family_for(source.config)
    max_chunks = int(os.environ.get("MTK_MAX_CHUNKS") or recipe.max_chunks)
    plan = families.mtk_plan(family, source.config, max_chunks)
    window = recipe.cache_size
    script = examples_dir / "model_export_scripts" / plan.script
    streaming = plan.script in STREAMING_SCRIPTS
    if streaming and STREAMING_MARKER not in script.read_text(encoding="utf-8"):
        raise ExportError(
            f"{script} lacks the streaming calibration in third_party/executorch/patches/mediatek-lfm2.patch"
        )
    if plan.script in PER_LAYER_STATE_SCRIPTS and PER_LAYER_STATE_MARKER not in script.read_text(encoding="utf-8"):
        raise ExportError(f"{script} lacks the per-layer states in third_party/executorch/patches/mediatek-lfm2.patch")
    script_text = script.read_text(encoding="utf-8")
    if not streaming and (PATCH_MARKER not in script_text or WRITER_MARKER not in script_text):
        raise ExportError(f"{script} lacks third_party/executorch/patches/mediatek-calibration-as-arrays.patch")
    if families.text_config(families.mtk_model_config(source.config)).get("model_type") == "gemma3":
        for relative, marker in GEMMA3_MARKERS.items():
            if marker not in (examples_dir / relative).read_text(encoding="utf-8"):
                raise ExportError(f"{examples_dir / relative} lacks the patch third_party/executorch/{GEMMA_PATCH}")
    if kv and KV8_MARKER not in script_text:
        raise ExportError(f"{script} lacks third_party/executorch/patches/mediatek-kv8.patch")
    if os.environ.get("MTK_SKIP_DIM_ORDER") == "1" and SKIP_DIM_ORDER_MARKER not in script_text:
        raise ExportError(f"{script} lacks third_party/executorch/patches/mediatek-skip-dim-order.patch")
    if plan.script in ROPE_CONFIGS:
        config_file = examples_dir / "models" / "llm_models" / ROPE_CONFIGS[plan.script]
        if ROPE_MARKER not in config_file.read_text(encoding="utf-8"):
            raise ExportError(f"{config_file} lacks third_party/executorch/patches/mediatek-rope-theta.patch")

    output_repo = naming.output_repo(model_id, cfg.hub_org, cfg.repo_suffix)
    folder = naming.mtk_folder(soc)
    chunk_names = [naming.mtk_chunk_file(model_id, label, window, i, plan.num_chunks) for i in range(plan.num_chunks)]
    embedding_name = naming.mtk_embedding_file(model_id)
    for name in chunk_names:
        problems = naming.check_app_rules(output_repo, f"{folder}/{name}", BACKEND)
        if problems:
            raise ExportError("; ".join(problems))

    # Calibration memory is one prompt's steps at the full window (calibration_bytes), so
    # the corpus size is free and every prompt is kept. What is not free is the window: a
    # host that cannot hold one prompt's steps cannot build this window at all, and says so
    # rather than being taken down by the OOM killer half an hour in.
    prompts_text = (examples_dir / recipe.calibration).read_text(encoding="utf-8")
    lines = [line for line in prompts_text.splitlines() if line.strip()]
    budget = host_budget(host_info())
    prompts = len(lines) + (recipe.long_samples if streaming else 0)
    params = source.total_params  # eligibility refuses a model without it
    needed = calibration_bytes(source.config, recipe, prompts, params, streaming=streaming)
    if budget is not None and needed > budget:
        what = (
            "the streaming calibration and the lowering"
            if streaming
            else f"one prompt's {1 + recipe.response_cap} steps"
        )
        raise SkipExport(
            f"calibration at a {window}-token cache needs about {needed:,} B for {what}, this host has {budget:,} B"
        )

    # And the same question for disk, because keeping one prompt in memory put every other
    # prompt's steps in the Arrow cache instead. Filling the disk half way through shows up
    # as a write error inside datasets with nothing pointing at the window, so it is worth a
    # sentence up front. The margin covers the checkpoint, the chunk outputs and the swap
    # file, which all sit on the same filesystem.
    disk_needed = calibration_disk_bytes(source.config, recipe, prompts, streaming=streaming) + DISK_MARGIN_BYTES
    work_dir.mkdir(parents=True, exist_ok=True)  # disk_usage needs it to exist
    disk_free = shutil.disk_usage(work_dir).free
    if disk_needed > disk_free:
        raise SkipExport(
            f"calibration at a {window}-token cache writes about {disk_needed:,} B of prepared "
            f"inputs, this host has {disk_free:,} B free on {work_dir}"
        )
    dataset = recipe.calibration
    if prompts < len(lines):
        work_dir.mkdir(parents=True, exist_ok=True)
        trimmed = work_dir / "calibration-prompts.txt"
        trimmed.write_text("\n".join(lines[:prompts]) + "\n", encoding="utf-8")
        dataset = str(trimmed.resolve())

    tools = tool_versions(tool_python)
    for package, pinned in (("mtk_converter", "MTK_CONVERTER_VERSION"), ("mtk-neuron", "MTK_NEURON_VERSION")):
        expected = settings.read_env_file(settings.CONFIG_DIR / "versions.env")[pinned]
        if not (tools.get(package) or "").startswith(expected):
            raise ExportError(f"{package} is {tools.get(package)}, config/versions.env pins {expected}")

    backend_dir = out_dir / folder
    backend_dir.mkdir(parents=True, exist_ok=True)
    # The scripts name their outputs after the weight directory.
    weight_dir = work_dir / "weights" / naming.source_name(model_id)
    print(f"==> {model_id}@{source.sha[:12]}: {plan.script}, {plan.num_chunks} chunks, {soc}, window {window}")

    started = time.time()
    hub.download(source, weight_dir)
    weights = None
    model_type = families.text_config(source.config).get("model_type") or ""
    if weights_from:
        weights = apply_gptq(tool_python, Path(weights_from).resolve(), weight_dir, model_type, source.sha, work_dir)
    key_scales = None
    if kv:
        # Per-dimension key scales in the weights (pipeline/mtk_kfold.py, finding 57), measured on
        # the prompts this export calibrates on, before the config is rewritten in MediaTek's spelling.
        prompts_file = Path(dataset) if Path(dataset).is_absolute() else examples_dir / dataset
        key_scales = tool_module(
            tool_python, ["pipeline.mtk_kfold", "--weights", str(weight_dir), "--prompts", str(prompts_file),
                          "--model-type", model_type], work_dir / "key-scales.json",
        )  # fmt: skip
    # Zero rows until the head splits into bands the MT6991 NPU writes in place (pipeline/mtk_head.py,
    # finding 55); a head that already does is left alone.
    head = tool_module(
        tool_python, ["pipeline.mtk_head", "--weights", str(weight_dir), "--model-type", model_type],
        work_dir / "head.json",
    )  # fmt: skip
    tokenizer, licenses = copy_side_files(source, weight_dir, out_dir)
    # The MediaTek script reads the weights' own config.json: give it the keys it expects
    # (hub.normalize_config: the first LFM2 checkpoints spell them the older way).
    # Gemma 3's keys in MediaTek's spelling (families.mtk_model_config).
    model_config = families.mtk_model_config(
        hub.normalize_config(json.loads((weight_dir / "config.json").read_text(encoding="utf-8")))
    )
    if plan.tokenizer:
        model_config["tokenizer"] = plan.tokenizer
    (weight_dir / "config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")
    bos, eos = hub.special_token_ids(source)

    corpus = None
    if streaming:
        sources_dir = work_dir / "calibration-sources"
        mtk_corpus.fetch(sources_dir)
        dataset = str((work_dir / f"calibration-{window}.jsonl").resolve())
        summary_path = work_dir / f"calibration-{window}.json"
        build_env = tool_env(tool_python, dict(os.environ))
        build_env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT), build_env.get("PYTHONPATH")) if p)
        subprocess.run(
            [
                tool_python, "-m", "pipeline.mtk_corpus",
                "--weights", str(weight_dir), "--sources", str(sources_dir),
                "--window", str(window), "--response-cap", str(recipe.response_cap),
                "--samples", str(recipe.long_samples),
                "--short-prompts", str(examples_dir / recipe.calibration),
                "--out", dataset, "--summary", str(summary_path),
            ],
            check=True, cwd=REPO_ROOT, env=build_env,
        )  # fmt: skip
        corpus = json.loads(summary_path.read_text(encoding="utf-8"))

    # The script runs in the run's own copy of the scripts, so every path handed to it is absolute:
    # a relative --work (or tool python) would be read from that copy (codex review of #30).
    tool, config_path = script_paths(tool_python, weight_dir)
    command = export_command(tool, plan, recipe, soc, config_path, dataset)
    run_dir = private_examples(examples_dir, work_dir)
    print("==> " + " ".join(command) + f"  (in {run_dir})")
    export_started = time.time()
    env = tool_env(tool_python, dict(os.environ))
    with MemorySampler() as memory:
        subprocess.run(command, check=True, cwd=run_dir, env=env)
    export_seconds = time.time() - export_started

    exp = exp_name(weight_dir, recipe.precision, plan.num_chunks)
    built = [run_dir / "pte" / exp / f"{exp}_{i}.pte" for i in range(plan.num_chunks)]
    missing = [p.name for p in built if not p.is_file()]
    if missing:
        raise ExportError(f"the export wrote no {missing} in {run_dir / 'pte' / exp}")
    kv_quant = read_kv_quant(run_dir / "pte" / exp, plan.num_chunks) if kv else None
    chunks = []
    for path, name in zip(built, chunk_names, strict=True):
        shutil.move(str(path), backend_dir / name)
        chunks.append(backend_dir / name)
    embedding = backend_dir / embedding_name
    shutil.move(str(weight_dir / f"embedding_{weight_dir.name}_fp32.bin"), embedding)
    c = families.text_config(source.config)
    # As wide as the head: pipeline/mtk_head.py pads both with the same zero rows.
    expected_bytes = head["head_rows"] * int(c["hidden_size"]) * 4
    if embedding.stat().st_size != expected_bytes:
        raise ExportError(f"embedding table is {embedding.stat().st_size:,} B, expected {expected_bytes:,} B")

    check = structural_check(tool_python, chunks, exp, recipe)
    runner = {
        **runner_settings(source.config, recipe, bos, eos),
        # The logits' width: the head's rows, zero rows included (pipeline/mtk_head.py).
        "vocab_size": head["head_rows"],
        # mtk_llama_executor_runner --cache_type; a runner that hands the cache to another engine
        # dequantizes with kv_quant's scales (zero point 0). Inputs and outputs are indexed in each
        # chunk's own method signature, and every output shares the scale of the input it becomes.
        **({"cache_type": "int8", "kv_quant": kv_quant} if kv else {}),
        "state_layout": state_layout(plan.script),
        "tokenizer_path": tokenizer,
        "token_embedding_path": embedding_name,
        "model_package_paths": chunk_names,
    }
    sdk_versions = settings.read_env_file(settings.CONFIG_DIR / "versions.env")
    sdk = {
        "name": "NeuroPilot Express SDK",
        "build": sdk_versions["NEUROPILOT_SDK_BUILD"],
        "mtk_converter": tools.get("mtk_converter"),
        "mtk_neuron": tools.get("mtk-neuron"),
    }
    files = [
        {"path": f"{folder}/{p.name}", "bytes": p.stat().st_size, "sha256": sha256(p)} for p in [*chunks, embedding]
    ]
    report = {
        **({"weights": weights} if weights else {}),
        "head": head,
        **(
            {
                "kv_cache": {
                    "bits": kv,
                    "dtype": "int8",
                    "scheme": "per-tensor symmetric, one scale per layer's K or V",
                    "io": "int8 cache inputs and outputs",
                    **({"key_scales": key_scales} if key_scales else {}),
                }
            }
            if kv
            else {}
        ),
        "backend": BACKEND,
        "target": soc.lower(),
        "target_name": SOC_NAMES[soc],
        "tokenizer": tokenizer,
        "output_repo": output_repo,
        "source": source_report(source, verdict.family, verdict.variant, licenses),
        "toolchain": {k: v for k, v in tools.items() if k not in ("mtk_converter", "mtk-neuron")},
        "neuropilot": sdk,
        "recipe": {
            "script": plan.script,
            "precision": recipe.precision,
            "num_chunks": plan.num_chunks,
            "prompt_tokens": recipe.prompt_tokens,
            "cache_size": window,
            "calibration": (
                {**corpus, "short_prompts": recipe.calibration}
                if corpus
                else {
                    "prompts": recipe.calibration,
                    "prompts_used": prompts,
                    "prompts_available": len(lines),
                    "preformatter": plan.preformatter,
                }
            ),
            "label": f"NeuroPilot {label}, {plan.num_chunks} chunks",
            "kv_bits": kv,
            "skip_dim_order": os.environ.get("MTK_SKIP_DIM_ORDER") == "1",
            "weights": "gptq" if weights else "round-to-nearest",
            "description": (
                f"ExecuTorch {tools['executorch']} MediaTek LLM export (`examples/mediatek`, "
                f"`{plan.script}`): {recipe.precision} (16-bit activations, "
                f"{recipe.precision.rsplit('W', 1)[-1]}-bit weights"
                + (", their 4-bit values solved with GPTQ on NeuroPilot's per-row grid" if weights else "")
                + (", an 8-bit KV cache held as int8 by the runner" if kv else "")
                + ") calibrated on "
                + (
                    f"{mtk_corpus.describe(corpus)}, "
                    if corpus
                    else (
                        f"MediaTek's `{recipe.calibration.rsplit('/', 1)[-1]}` prompts ({prompts} of "
                        f"{len(lines)}) in the {plan.preformatter} chat template, "
                    )
                )
                + f"cut into {plan.num_chunks} chunks, with a {recipe.prompt_tokens}-token "
                f"prompt graph and a one-token generation graph over a {window}-token cache, "
                f"compiled with MediaTek NeuroPilot Express SDK (mtk_converter {sdk['mtk_converter']}, "
                f"mtk_neuron {sdk['mtk_neuron']}) for {soc} ({SOC_NAMES[soc]})."
            ),
        },
        "window": {
            "context": window,
            "reason": (
                "forced with --context (static NPU graphs)"
                if context is not None
                else "fixed by mtk.cache_size (static NPU graphs)"
            ),
            "kv_cache_bytes_per_token": None,
        },
        "runner": runner,
        "files": files,
        "host": {
            **host_info(),
            "peak_rss_export_bytes": children_peak_rss(),
            **memory.result(),
            "export_seconds": round(export_seconds, 1),
            "total_seconds": round(time.time() - started, 1),
        },
        "metadata": {},
        "smoke": check,
        # What this window computes differently from Hugging Face (families.mtk_limits); the card
        # states each.
        **({"limits": limits} if (limits := families.mtk_limits(source.config, window)) else {}),
        "measuring_gate": gate.measuring_gate(check.get("stats")),
        "run": manifest.run_info(),
    }
    (backend_dir / "config.json").write_text(
        json.dumps(manifest.backend_config(report), indent=2) + "\n", encoding="utf-8"
    )
    (backend_dir / report_file(window)).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not keep_work:
        shutil.rmtree(work_dir, ignore_errors=True)  # with the run's own copy of the scripts
    if not check["passed"]:
        raise ExportError("structural check failed: " + "; ".join(check["problems"]))
    return report
