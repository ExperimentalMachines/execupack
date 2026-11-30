"""pipeline/mtk_gptq.py: GPTQ onto NeuroPilot's 4-bit grid, and the codes reaching the export intact."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from pipeline import mtk_gptq  # noqa: E402


def neuropilot_codes(weight):
    """What NeuroPilot's 4-bit weight quantizer makes of ``weight``: torchao's per-channel min-max
    observer with MediaTek's A16W4 weight spec (backends/mediatek/quantizer/qconfig.py,
    get_a16w4_quant_config with is_per_channel=True), then per-channel quantization."""
    from torchao.quantization.pt2e import PerChannelMinMaxObserver

    observer = PerChannelMinMaxObserver(
        ch_axis=0, dtype=torch.int8, quant_min=-8, quant_max=7, qscheme=torch.per_channel_affine, eps=1e-6
    )
    observer(weight)
    scale, zero_point = observer.calculate_qparams()
    q = torch.clamp(torch.round(weight / scale.unsqueeze(1)) + zero_point.unsqueeze(1), -8, 7)
    return q.to(torch.int8)


def hessian(width, rows=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, width, generator=g) * torch.linspace(0.2, 3.0, width)
    return x.T @ x / rows


def test_packed_codes_unpack_to_themselves():
    codes = torch.randint(-8, 8, (5, 12), dtype=torch.int8)
    assert torch.equal(mtk_gptq.unpack(mtk_gptq.pack(codes)), codes)


def test_the_solved_weights_round_back_to_the_solved_codes_through_neuropilots_own_observer():
    # The whole scheme rests on this: the export never hears of GPTQ, it only measures each row's
    # min and max again, so those must give back the solve's grid and every code exactly.
    g = torch.Generator().manual_seed(1)
    weight = torch.randn(48, 64, generator=g) * 0.05
    weight[3] += 0.4  # a row with an outlier
    weight[7] = weight[7].abs()  # a row that is all positive, whose zero point clamps
    codes, scale, zp = mtk_gptq.solve_weight(weight, hessian(64))
    deq = mtk_gptq.dequantize(codes, scale, zp)
    assert mtk_gptq.check(deq, codes)["mismatched"] == 0
    assert torch.equal(neuropilot_codes(deq), codes)


def test_gptq_beats_plain_rounding_on_the_error_it_minimises():
    g = torch.Generator().manual_seed(2)
    weight = torch.randn(32, 128, generator=g) * 0.05
    h = hessian(128)
    codes, scale, zp = mtk_gptq.solve_weight(weight, h)
    gptq = mtk_gptq.hessian_error(weight, mtk_gptq.dequantize(codes, scale, zp), h)
    rtn = mtk_gptq.hessian_error(weight, mtk_gptq.mtk_w4(weight), h)
    assert gptq < rtn


def test_plain_rounding_matches_neuropilots_quantizer():
    g = torch.Generator().manual_seed(3)
    weight = torch.randn(16, 32, generator=g)
    observed = neuropilot_codes(weight)
    from torchao.quantization.pt2e import PerChannelMinMaxObserver

    observer = PerChannelMinMaxObserver(
        ch_axis=0, dtype=torch.int8, quant_min=-8, quant_max=7, qscheme=torch.per_channel_affine, eps=1e-6
    )
    observer(weight)
    scale, zero_point = observer.calculate_qparams()
    expected = (observed.float() - zero_point.unsqueeze(1).float()) * scale.unsqueeze(1)
    assert torch.allclose(mtk_gptq.mtk_w4(weight), expected)


def checkpoint(tmp_path, model_type, tied=True):
    from safetensors.torch import save_file

    weights = tmp_path / "weights"
    weights.mkdir()
    g = torch.Generator().manual_seed(4)
    state = {
        "model.embed_tokens.weight": torch.randn(10, 8, generator=g).to(torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8, generator=g).to(torch.bfloat16),
        "model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
    }
    if not tied:
        state["lm_head.weight"] = torch.randn(10, 8, generator=g).to(torch.bfloat16)
    save_file(dict(list(state.items())[:2]), str(weights / "model-00001-of-00002.safetensors"))
    save_file(dict(list(state.items())[2:]), str(weights / "model-00002-of-00002.safetensors"))
    (weights / "model.safetensors.index.json").write_text("{}")
    (weights / "config.json").write_text(json.dumps({"model_type": model_type, "tie_word_embeddings": tied}))
    return weights, state


def solved_codes(tmp_path, state, untie):
    q = state["model.layers.0.self_attn.q_proj.weight"].float()
    head = state.get("lm_head.weight", state["model.embed_tokens.weight"]).float()
    solved = {
        "model.layers.0.self_attn.q_proj.weight": mtk_gptq.solve_weight(q, hessian(8)),
        "lm_head.weight": mtk_gptq.solve_weight(head, hessian(8)),
    }
    out = tmp_path / "codes"
    meta = {"revision": "abc", "config_overrides": mtk_gptq.UNTIE if untie else {}, "head": True, "rows": 3}
    mtk_gptq.write_codes(solved, out, meta)
    return out, solved


@pytest.mark.parametrize(("model_type", "head_key"), [("qwen3", "lm_head.weight"), ("lfm2", "model.lm_head.weight")])
def test_apply_writes_the_solved_weights_and_unties_the_head_where_mediatek_reads_it(tmp_path, model_type, head_key):
    from safetensors.torch import load_file

    weights, state = checkpoint(tmp_path, model_type, tied=True)
    codes_dir, solved = solved_codes(tmp_path, state, untie=True)

    result = mtk_gptq.apply(codes_dir, weights, model_type)

    assert sorted(p.name for p in weights.iterdir()) == ["config.json", "model.safetensors"]
    written = load_file(str(weights / "model.safetensors"))
    for key, (codes, scale, zp) in solved.items():
        target = head_key if key == "lm_head.weight" else key
        assert written[target].dtype == torch.float32
        assert torch.equal(written[target], mtk_gptq.dequantize(codes, scale, zp))
        assert torch.equal(neuropilot_codes(written[target]), codes)
    # The embedding the runner reads from disk stays the original; the untouched weights keep their dtype.
    assert torch.equal(written["model.embed_tokens.weight"], state["model.embed_tokens.weight"])
    assert written["model.norm.weight"].dtype == torch.bfloat16
    config = json.loads((weights / "config.json").read_text())
    assert config["tie_word_embeddings"] is False and config["tie_embedding"] is False
    assert result["replaced"] == 2 and result["revision"] == "abc"


def test_apply_replaces_an_untied_head_in_place(tmp_path):
    from safetensors.torch import load_file

    weights, state = checkpoint(tmp_path, "llama", tied=False)
    codes_dir, solved = solved_codes(tmp_path, state, untie=False)
    mtk_gptq.apply(codes_dir, weights, "llama")
    written = load_file(str(weights / "model.safetensors"))
    assert torch.equal(written["lm_head.weight"], mtk_gptq.dequantize(*solved["lm_head.weight"]))
    assert json.loads((weights / "config.json").read_text())["tie_word_embeddings"] is False  # as it was
