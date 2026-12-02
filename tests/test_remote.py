"""The Modal side (pipeline/remote.py): what a window asks for, and that the exports go there.

Nothing here talks to Modal. The limits are the ones Modal enforced when probed on 2026-10-07:
a Sandbox may ask for 344064 MiB and 64 physical cores, and a larger request is refused.
"""

import json
import os
import subprocess

import pytest
from conftest import TOTAL_PARAMS, hf_config

from pipeline import export_mtk, export_qnn, export_xnnpack, families, remote, settings, sizing

CFG = settings.load()
WINDOWS = (2048, 4096, 8192, 16384, 32768)


def arch(model_id):
    return families.architecture(hf_config(model_id), TOTAL_PARAMS[model_id])


def test_modal_is_configured_with_the_limits_it_enforced():
    assert CFG.modal.max_memory_mib == 344064
    assert 0 < CFG.modal.cpu <= 64
    # A Sandbox lives at most 24 h, and the GitHub job that waits on it at most 350 min.
    assert CFG.modal.timeout_minutes < 350


@pytest.mark.parametrize("backend", ["xnnpack", "vulkan"])
def test_the_export_llm_backends_run_on_modal_up_to_its_ceiling(backend):
    (tier,) = getattr(CFG, backend).runner_tiers
    assert tier.label == settings.MODAL_TIER
    assert tier.ram_bytes == CFG.modal.max_memory_mib * 2**20
    assert tier.swap_gib == 0


@pytest.mark.parametrize(
    "model_id", ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "meta-llama/Llama-3.2-1B-Instruct"]
)
@pytest.mark.parametrize("backend", ["xnnpack", "vulkan"])
def test_every_window_up_to_32k_fits_a_sandbox(model_id, backend):
    # Everything Blacksmith ever built fits, Qwen3-4B at 32k (about 134 GiB) included.
    tiers = getattr(CFG, backend).runner_tiers
    for window in WINDOWS:
        assert export_xnnpack.pick_runner(arch(model_id), window, tiers, backend), window
        need = sizing.host_need_bytes(arch(model_id), window, backend)
        assert remote.memory_request(need, CFG.modal) is not None


def test_the_request_is_the_need_plus_the_margin_in_whole_mib():
    need = 10 * 2**30
    mib = remote.memory_request(need, CFG.modal)
    assert mib * 2**20 >= need * CFG.modal.memory_margin
    assert (mib - 1) * 2**20 < need * CFG.modal.memory_margin
    # Past the ceiling there is nothing to ask for.
    assert remote.memory_request(CFG.modal.max_memory_mib * 2**20, CFG.modal) is None


def test_torch_comes_from_the_cpu_index():
    pins = remote.cpu_pins(settings.ROOT / "requirements/export-xnnpack.txt")
    assert pins and all(p.startswith(("torch==", "torchvision==")) for p in pins)
    assert remote.CPU_INDEX == "https://download.pytorch.org/whl/cpu"


def test_the_image_carries_what_the_pipeline_reads():
    for name in remote.REPO_DIRS:
        assert (settings.ROOT / name).is_dir(), name
    assert {"pipeline", "config", "third_party", "requirements"} <= set(remote.REPO_DIRS)


@pytest.mark.parametrize("workflow", ["export-xnnpack.yml"])
def test_the_workflow_sends_each_window_to_modal_with_its_own_memory(workflow):
    text = (settings.ROOT / ".github/workflows" / workflow).read_text(encoding="utf-8")
    assert "python -m pipeline modal-run --memory-mib" in text
    assert "MEMORY_MIB: ${{ matrix.entry.memory_mib }}" in text
    assert "MODAL_TOKEN_ID: ${{ secrets.MODAL_TOKEN_ID }}" in text
    # The heavy toolchain stays off the runner.
    assert "./.github/actions/setup-export" not in text


def test_the_mediatek_workflow_runs_each_window_on_the_blacksmith_tier_it_was_sized_for():
    # Branch mtk-w4a16kv8: on Blacksmith, not Modal (main's version sends a Sandbox per window).
    text = (settings.ROOT / ".github/workflows/export-mtk.yml").read_text(encoding="utf-8")
    assert "runs-on: ${{ inputs.runner || matrix.entry.runner }}" in text
    assert 'swap-gib: "${{ inputs.swap_gib || matrix.entry.swap_gib }}"' in text
    assert 'TOOL_PYTHON="$tool_python" bash scripts/mtk-setup.sh' in text
    # The GPTQ codes are solved once and every window's job reads them.
    assert "python -m pipeline mtk-solve" in text
    assert 'echo "MTK_WEIGHTS_FROM=$WORK_DIR/mtk-codes"' in text
    # kv_bits "none" reaches the export as an empty MTK_KV_BITS (a dispatch cannot send an empty input).
    assert "MTK_KV_BITS: ${{ inputs.kv_bits != 'none' && inputs.kv_bits || '' }}" in text
    assert "timeout-minutes: 350" in text


def test_the_neuropilot_sdk_is_fetched_at_run_time_and_never_put_in_the_image():
    setup = (settings.ROOT / "scripts/mtk-setup.sh").read_text(encoding="utf-8")
    assert "sha256sum -c -" in setup and 'rm -rf "$sdk" "$sdk.tar.gz"' in setup
    image = (settings.ROOT / "pipeline/remote.py").read_text(encoding="utf-8").split("def image(")[1]
    assert "NEUROPILOT_SDK_URL" not in image.split("def _stream(")[0]


@pytest.mark.parametrize(
    ("window", "cores", "minutes"),
    [(2048, 8, 240), (4096, 8, 240), (8192, 32, 330), (16384, 32, 330), (32768, 64, 330)],
)
def test_a_mediatek_window_gets_more_cores_and_time_as_it_grows(window, cores, minutes):
    assert export_mtk.modal_shape(window) == (cores, minutes)
    assert cores <= 64


def test_a_window_past_every_shape_is_left_out_not_fatal():
    assert export_mtk.modal_shape(65536) is None


def test_the_qualcomm_workflow_sends_each_window_with_its_memory_cores_and_minutes():
    text = (settings.ROOT / ".github/workflows/export-qnn.yml").read_text(encoding="utf-8")
    assert '--memory-mib "$MEMORY_MIB" --cpu "$CORES" --timeout-minutes "$SANDBOX_MINUTES"' in text
    assert "--requirements requirements/export-qnn.txt" in text
    # QAIRT is downloaded inside each Sandbox now; no Actions cache keeps a copy.
    assert "actions/cache" not in text
    assert max(minutes for _, _, minutes in export_qnn.QNN_MODAL_SHAPES) < 350
    assert "timeout-minutes: 350" in text


@pytest.mark.parametrize(
    ("model_id", "cores"),
    [
        ("HuggingFaceTB/SmolLM2-360M-Instruct", 16),
        ("Qwen/Qwen3-0.6B", 16),
        ("meta-llama/Llama-3.2-1B-Instruct", 16),
        ("Qwen/Qwen3-1.7B", 64),
        ("Qwen/Qwen3-4B", 64),
    ],
)
def test_a_qualcomm_export_fits_a_sandbox_at_every_window_it_is_given(model_id, cores):
    for window in (2048, 4096, 8192):
        need, got_cores, minutes = export_qnn.modal_request(TOTAL_PARAMS[model_id], window)
        # Qwen3-0.6B measured 15.6 GB of RSS at 2k and 4k (findings 8 and 10): asked for above that.
        assert need >= 15_702_085_632
        assert remote.memory_request(need, CFG.modal) is not None
        assert got_cores == cores and minutes < 350  # inside the GitHub-hosted job that waits


def test_the_matrix_entry_shape_the_workflow_reads():
    entry = {"context": 2048, "runner": "modal", "swap_gib": 0, "memory_mib": 6286}
    assert json.loads(json.dumps(entry))["memory_mib"] == 6286


@pytest.mark.parametrize(
    ("script", "status"),
    [("true", 0), ("exit 4", 4), ("false || exit $?", 1), ("echo report; exit 1", 1)],
)
def test_the_sandbox_script_keeps_the_steps_status_and_always_syncs(script, status, tmp_path):
    # The EXIT trap runs sync on every way out, an explicit `exit` included, and the step's
    # status survives it, exit 4 (a window that cannot be built) above all. sync is stood in
    # for by a marker file, since there is no Volume here.
    marker = tmp_path / "synced"
    wrapped = remote.wrap(script).replace(f"sync {remote.VOLUME_MOUNT}", f"touch {marker}")
    env = dict(os.environ, IN=str(tmp_path / "in"), OUT=str(tmp_path / "out"), WORK=str(tmp_path / "w"))
    assert subprocess.run(["bash", "-c", wrapped], env=env).returncode == status
    assert marker.exists()


def test_a_failed_sync_fails_a_step_that_had_succeeded(tmp_path):
    env = dict(os.environ, IN=str(tmp_path / "in"), OUT=str(tmp_path / "out"), WORK=str(tmp_path / "w"))
    failing = remote.wrap("true").replace(f"sync {remote.VOLUME_MOUNT}", "false")
    assert subprocess.run(["bash", "-c", failing], env=env, capture_output=True).returncode == 1
    # A step that already failed keeps its own status.
    skipped = remote.wrap("exit 4").replace(f"sync {remote.VOLUME_MOUNT}", "false")
    assert subprocess.run(["bash", "-c", skipped], env=env, capture_output=True).returncode == 4


def test_the_run_that_built_a_file_reaches_the_sandbox():
    assert {"GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"} <= set(remote.PASSTHROUGH)


def test_the_container_peak_is_read_from_its_cgroup(tmp_path):
    from pipeline.exporting import MemorySampler

    current = tmp_path / "memory.current"
    current.write_text("3221225472\n")
    sampler = MemorySampler(meminfo=tmp_path / "missing", cgroup=(tmp_path / "absent", current))
    sampler.sample()
    current.write_text("1073741824\n")
    sampler.sample()
    assert sampler.result()["peak_cgroup_bytes"] == 3221225472
    assert MemorySampler(meminfo=tmp_path / "missing", cgroup=()).result()["peak_cgroup_bytes"] is None


def test_vulkan_files_are_built_only_from_solved_codes_in_the_xnnpack_window_jobs():
    workflows = settings.ROOT / ".github/workflows"
    # No workflow of its own: one could only solve again or round to nearest.
    assert not (workflows / "export-vulkan.yml").exists()
    text = (workflows / "export-xnnpack.yml").read_text(encoding="utf-8")
    # Asked for only on a run that solves 8da4w codes, never a rounded or fp32 one.
    lines = text.splitlines()
    guard = lines[next(i for i, line in enumerate(lines) if 'WITH_VULKAN="--with-vulkan"' in line) - 1]
    assert '"$VULKAN" = "true"' in guard and '"$GPTQ" = "true"' in guard and '"$QMODE" = "8da4w"' in guard
    assert '--backend xnnpack --contexts "$CONTEXTS" $WITH_VULKAN' in text
    # Every Vulkan export in every workflow carries the solve's codes and its XNNPACK twin.
    for wf in workflows.glob("*.yml"):
        body = wf.read_text(encoding="utf-8")
        for chunk in body.split("python -m pipeline export-vulkan")[1:]:
            command = " ".join(chunk.split("\n")[:2])
            assert '--codes "$IN/codes.pt"' in command and "--gate-proxy" in command, wf.name
    # The CPU file is published before the GPU Sandbox starts, in a Sandbox of its own, so a
    # GPU failure or timeout never costs it; the GPU file publishes only once its twin is out.
    publish_cpu = text.index('publish-hf "$WORK_DIR/out" --backend xnnpack')
    gpu_sandbox = text.index('--memory-mib "$VULKAN_MEMORY_MIB"')
    publish_gpu = text.index('publish-hf "$WORK_DIR/vulkan-out" --backend vulkan')
    assert publish_cpu < gpu_sandbox < publish_gpu
    gpu_step = text[text.rindex("- name:", 0, publish_gpu) : publish_gpu]
    assert "steps.publish_xnnpack.outcome == 'success'" in gpu_step and "env.VULKAN_BUILT == '1'" in gpu_step
    assert "VULKAN_FAILED=1" in text and "env.VULKAN_FAILED == '1'" in text
    # Its GitHub release, likewise, only beside its twin's and after its own Hub publish.
    release_gpu = text.index('publish-release "$WORK_DIR/vulkan-out" --backend vulkan')
    release_step = text[text.rindex("- name:", 0, release_gpu) : release_gpu]
    assert "steps.release_xnnpack.outcome == 'success'" in release_step
    assert "(!inputs.publish_hf || steps.publish_vulkan.outcome == 'success')" in release_step


def test_only_the_export_reads_another_runs_codes_and_the_solve_uploads_its_own():
    text = (settings.ROOT / ".github/workflows/export-mtk.yml").read_text(encoding="utf-8")
    upload = text.split("actions/upload-artifact")[1].split("- uses:")[0]
    download = text.split("actions/download-artifact")[1].split("- name:")[0]
    assert "name: mtk-gptq-${{ github.run_id }}" in upload and "run-id" not in upload
    assert "run-id: ${{ inputs.codes_from_run || github.run_id }}" in download


def test_a_finished_mediatek_run_is_published_from_its_artifacts_with_inputs_only_through_env():
    text = (settings.ROOT / ".github/workflows/export-mtk.yml").read_text(encoding="utf-8")
    job = text.split("\n  publish_from_run:\n", 1)[1]
    assert "if: ${{ inputs.publish_from_run != '' }}" in job
    assert "${{" not in job.split("run: |", 1)[1]  # no input reaches the shell except through env
    assert "run-id: ${{ inputs.publish_from_run }}" in job and "pattern: mtk-mt*" in job
    # Only the chips the dispatch names, never whatever chip folders an artifact holds.
    assert "SOCS: ${{ inputs.socs }}" in job and 'if [ -z "$SOCS" ]' in job
    assert '[[ "$wanted" != *" $target "* ]]' in job
    assert '[ "$REPLACE_SHARED" = "true" ] && args+=(--replace-shared)' in job
    assert "[ -d artifacts/mtk ] && dirs+=(artifacts)" in job  # a run with one window
    assert 'python -m pipeline publish-release "$dir" --backend mtk --target "$target"' in job
    # and the export jobs stand down
    assert "    if: ${{ inputs.publish_from_run == '' }}\n" in text
