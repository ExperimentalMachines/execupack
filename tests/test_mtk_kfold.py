"""pipeline/mtk_kfold.py: per-dimension key scales folded into the weights (finding 57)."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from test_mtk_gptq import hessian, neuropilot_codes  # noqa: E402  (pytest puts tests/ on sys.path)

from pipeline import mtk_gptq, mtk_kfold  # noqa: E402

TINY = dict(vocab_size=64, hidden_size=64, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2)


def tiny(model_type):
    """A small random model of each MediaTek family, with lopsided keys like Qwen3-0.6B's."""
    if model_type == "qwen3":
        cfg = transformers.Qwen3Config(**TINY, num_hidden_layers=2, head_dim=16)
    elif model_type == "gemma3_text":
        cfg = transformers.Gemma3TextConfig(**TINY, num_hidden_layers=2, head_dim=16, sliding_window=4)
    elif model_type == "lfm2":
        cfg = transformers.Lfm2Config(**TINY, num_hidden_layers=3, full_attn_idxs=[0, 2])
    else:
        cfg = transformers.LlamaConfig(**TINY, num_hidden_layers=2)
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(cfg).float().eval()
    lay = mtk_kfold.layout(model_type)
    with torch.no_grad():
        for layer in model.model.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            if lay.k_norm:
                getattr(attn, lay.k_norm).weight.uniform_(0.5, 2.0)
                getattr(attn, lay.k_norm).weight[3] = 40.0  # one outlier dimension, as in Qwen3's k_norm
                getattr(attn, lay.q_norm).weight.uniform_(0.5, 2.0)
            else:
                attn.k_proj.weight[5] *= 40.0  # one outlier row of one kv head
    return model, lay


def samples(n=3, length=12):
    g = torch.Generator().manual_seed(1)
    return [torch.randint(0, 64, (length,), generator=g).tolist() for _ in range(n)]


@pytest.mark.parametrize("model_type", ["qwen3", "gemma3_text", "lfm2", "llama"])
def test_folding_changes_no_output_and_flattens_the_keys(model_type):
    model, lay = tiny(model_type)
    ids = torch.tensor(samples(1, 16))
    with torch.no_grad():
        before = model(ids).logits

    r = mtk_kfold.measure(model, samples(), lay)
    assert set(r) == {i for i, layer in enumerate(model.model.layers) if hasattr(layer, "self_attn")}
    per_head = lay.k_norm is None
    layer_scales = {i: mtk_kfold.scales(v, per_head) for i, v in r.items()}
    state = {k: v.clone() for k, v in model.state_dict().items()}
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    changed = mtk_kfold.fold(state, layer_scales, lay, cfg.num_attention_heads, head_dim)
    assert changed == 2 * len(layer_scales)
    model.load_state_dict(state)

    with torch.no_grad():
        after = model(ids).logits
    # q.k is unchanged up to fp32 rounding, so the model is the same model.
    assert torch.allclose(before, after, atol=1e-4, rtol=1e-4)

    # And every key dimension (the widest head's, where the scale is shared) now spans the same
    # range, the most lopsided layer's largest, so one int8 scale fits them all.
    flat = mtk_kfold.measure(model, samples(), lay)
    for i, v in flat.items():
        widest = v if per_head else v.amax(dim=0)
        assert torch.allclose(widest, widest.max().expand_as(widest), rtol=1e-4)
        assert torch.isclose(widest.max(), r[i].max(), rtol=1e-4)


def test_a_rope_pair_shares_one_scale():
    k = torch.zeros(5, 2, 8)
    k[..., 1] = 3.0
    k[..., 5] = 4.0  # dimension 1's RoPE partner (1 + 8/2)
    r = mtk_kfold.pair_magnitude(k).amax(dim=0)
    assert torch.allclose(r[:, 1], torch.tensor(5.0)) and torch.allclose(r[:, 5], torch.tensor(5.0))
    s = mtk_kfold.scales(r, per_head=True)
    assert torch.equal(s[:, :4], s[:, 4:])


def test_gptq_codes_survive_the_fold_into_projection_rows():
    # Llama-family models fold into k_proj/q_proj rows; NeuroPilot's 4-bit grid is per row, so a
    # scaled row must give back the solve's codes through NeuroPilot's own observer.
    g = torch.Generator().manual_seed(3)
    weight = torch.randn(32, 64, generator=g) * 0.05
    codes, scale, zp = mtk_gptq.solve_weight(weight, hessian(64))
    deq = mtk_gptq.dequantize(codes, scale, zp)
    rows = torch.rand(32, generator=g) * 0.999 + 1e-3
    for folded in (deq / rows[:, None], deq * rows[:, None]):
        assert torch.equal(neuropilot_codes(folded), codes)


def test_gemma_norms_are_folded_as_one_plus_w():
    lay = mtk_kfold.layout("gemma3_text")
    s = torch.full((2, 4), 0.5)
    state = {
        "model.layers.0.self_attn.k_norm.weight": torch.zeros(4),
        "model.layers.0.self_attn.q_norm.weight": torch.zeros(4),
    }
    mtk_kfold.fold(state, {0: s}, lay, n_heads=4, head_dim=4)
    assert torch.equal(1 + state["model.layers.0.self_attn.k_norm.weight"], torch.full((4,), 2.0))
    assert torch.equal(1 + state["model.layers.0.self_attn.q_norm.weight"], torch.full((4,), 0.5))


def test_an_unknown_family_is_refused():
    with pytest.raises(SystemExit, match="phi3"):
        mtk_kfold.layout("phi3")
