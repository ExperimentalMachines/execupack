"""pipeline/mtk_head.py: the output head padded to bands the MT6991 NPU writes in place (finding 55)."""

import json

import pytest

from pipeline import mtk_head


def test_band_starts_are_the_ones_measured_on_the_tablet():
    # docs/research finding 55: the NPU index of a token was off by each band's start mod 8.
    assert mtk_head.band_starts(151_936) == [0, 50_646, 101_291]  # Qwen3: 0/+6/+3
    assert mtk_head.band_starts(262_144) == [0, 52_429, 104_858, 157_287, 209_716]  # Gemma 3: 0/+5/+2/+7/+4
    assert [s % 8 for s in mtk_head.band_starts(151_936)] == [0, 6, 3]
    assert [s % 8 for s in mtk_head.band_starts(262_144)] == [0, 5, 2, 7, 4]


@pytest.mark.parametrize(
    ("vocab", "rows"),
    [
        (151_936, 151_944),  # Qwen3: 3 x 50,648
        (262_144, 262_160),  # Gemma 3: 5 x 52,432
        (49_152, 49_152),  # SmolLM2: one band
        (65_536, 65_536),  # LFM2.5: 2 x 32,768, right on the tablet
        (128_256, 128_256),  # Llama 3: 2 x 64,128
        (200_064, 200_064),  # Phi-4-mini: 4 x 50,016
    ],
)
def test_a_misaligned_head_is_padded_to_the_least_equal_aligned_bands(vocab, rows):
    assert mtk_head.padded_rows(vocab) == rows
    assert mtk_head.aligned(rows)
    if rows != vocab:
        n = mtk_head.bands(rows)
        assert rows % (n * 8) == 0  # equal bands of a multiple of 8
        assert all(w % (n * 8) for w in range(vocab, rows))


def test_padding_that_crosses_into_another_band_aligns_that_split():
    # 150 rows in bands of at most 64: three of 50 (misaligned), padded to three of 56.
    assert mtk_head.padded_rows(150, band_rows=64) == 168
    assert mtk_head.band_starts(168, band_rows=64) == [0, 56, 112]
    # 190 rows: bands of 64/63/63 start at 127; three of 64 fill the limit exactly.
    assert mtk_head.padded_rows(190, band_rows=64) == 192


def checkpoint(tmp_path, model_type, vocab, tied, head_key="lm_head.weight"):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    weights = tmp_path / "weights"
    weights.mkdir()
    g = torch.Generator().manual_seed(0)
    state = {
        "model.embed_tokens.weight": torch.randn(vocab, 4, generator=g).to(torch.bfloat16),
        "model.norm.weight": torch.ones(4, dtype=torch.bfloat16),
    }
    if not tied:
        state[head_key] = torch.randn(vocab, 4, generator=g)
    save_file(state, str(weights / "model.safetensors"))
    config = {"model_type": model_type, "vocab_size": vocab, "tie_word_embeddings": tied}
    (weights / "config.json").write_text(json.dumps(config))
    return weights, state


def test_a_tied_head_is_untied_and_the_head_and_embedding_padded_with_zero_rows(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file

    monkeypatch.setattr(mtk_head, "BAND_ROWS", 64)
    weights, state = checkpoint(tmp_path, "qwen3", 150, tied=True)

    report = mtk_head.pad(weights, "qwen3")

    written = load_file(str(weights / "model.safetensors"))
    assert written["lm_head.weight"].shape == (168, 4)
    assert torch.equal(written["lm_head.weight"][:150], state["model.embed_tokens.weight"])
    assert not written["lm_head.weight"][150:].any()
    # The embedding keeps every real row and gets the same zero rows, as wide as the config says.
    assert written["model.embed_tokens.weight"].shape == (168, 4)
    assert torch.equal(written["model.embed_tokens.weight"][:150], state["model.embed_tokens.weight"])
    assert not written["model.embed_tokens.weight"][150:].any()
    config = json.loads((weights / "config.json").read_text())
    assert config["vocab_size"] == 168 and config["tie_word_embeddings"] is False
    assert report == {"vocab_size": 150, "head_rows": 168, "padded": 18, "untied": True}


def test_a_tied_checkpoint_that_also_stores_its_head_is_untied(tmp_path, monkeypatch):
    # Qwen3-0.6B: tie_word_embeddings is true and model.safetensors holds lm_head.weight too.
    pytest.importorskip("torch")
    from safetensors.torch import load_file

    monkeypatch.setattr(mtk_head, "BAND_ROWS", 64)
    weights, _ = checkpoint(tmp_path, "qwen3", 150, tied=False)
    config = json.loads((weights / "config.json").read_text())
    (weights / "config.json").write_text(json.dumps({**config, "tie_word_embeddings": True}))

    assert mtk_head.pad(weights, "qwen3")["untied"] is True
    assert load_file(str(weights / "model.safetensors"))["lm_head.weight"].shape == (168, 4)
    assert json.loads((weights / "config.json").read_text())["tie_word_embeddings"] is False


def test_an_untied_head_is_padded_where_mediatek_reads_it(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file

    monkeypatch.setattr(mtk_head, "BAND_ROWS", 64)
    weights, state = checkpoint(tmp_path, "lfm2", 150, tied=False, head_key="model.lm_head.weight")
    mtk_head.pad(weights, "lfm2")
    written = load_file(str(weights / "model.safetensors"))
    assert written["model.lm_head.weight"].shape == (168, 4)
    assert torch.equal(written["model.lm_head.weight"][:150], state["model.lm_head.weight"])
    assert "lm_head.weight" not in written


def test_an_aligned_head_is_left_alone(tmp_path):
    pytest.importorskip("torch")
    weights, _ = checkpoint(tmp_path, "lfm2", 65_536 // 1024, tied=True)  # one band
    before = (weights / "model.safetensors").read_bytes()
    assert mtk_head.pad(weights, "lfm2") == {"vocab_size": 64, "head_rows": 64, "padded": 0}
    assert (weights / "model.safetensors").read_bytes() == before
