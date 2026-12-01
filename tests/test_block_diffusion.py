"""Project 3 (block diffusion): unit checks for the q-token decode call."""

from types import SimpleNamespace

import pytest

import llm_util
from simulate_inference_graph import DecodeGraph, parse_diffusion_settings


def _ctx():
    return SimpleNamespace(use_moe=False, moe_num_experts=1, attention_type="gqa", head_dim=None,
                           run_type="inference", model_type="llama")


def _shapes(q, ctx_len=520):
    return llm_util.autoregressive_decoder_gemm(
        _ctx(), batch_size=4, current_seq_len=ctx_len, d_model=4096, num_heads=32, kv_heads=8,
        intermediate_size=14336, vocab_size=128256, model_type="llama", query_tokens=q,
    )


def test_q1_shapes_are_single_token_decode():
    s = _shapes(1)
    assert s["qkv_proj"] == (4, 1, 4096, 4096 + 2 * 1024)
    assert s["attention_score"] == (4 * 8, 4, 128, 520)
    assert s["attention_output"] == (4 * 8, 4, 520, 128)
    assert s["ffn1"] == (4, 1, 4096, 2 * 14336)
    assert s["linear"] == (4, 1, 4096, 128256)


def test_q_scales_rows_not_weights():
    s1, s8 = _shapes(1), _shapes(8)
    for key in ("qkv_proj", "output_proj", "ffn1", "ffn2", "linear"):
        assert s8[key][1] == 8 * s1[key][1]
        assert s8[key][2:] == s1[key][2:]  # same weight matrix (K x N)
    # every query reads the whole context (bidirectional block = full rectangle)
    assert s8["attention_score"][1] == 8 * s1["attention_score"][1]
    assert s8["attention_score"][3] == s1["attention_score"][3]


def test_invalid_query_tokens():
    with pytest.raises(ValueError):
        _shapes(0)


def test_settings_parse():
    assert parse_diffusion_settings({}) is None
    assert parse_diffusion_settings({"diffusion": False, "block_size": 8}) is None
    s = parse_diffusion_settings({"diffusion": True, "block_size": 16, "rounds_per_block": 2})
    assert s == {"block_size": 16, "rounds_per_block": 2, "commit_pass": True,
                 "commit_pass_output_head": False, "kv_cache": True}
    with pytest.raises(ValueError):
        parse_diffusion_settings({"diffusion": True, "block_size": 0})


def test_sum_over_indices_uses_rapid_rule():
    # same rule as DecodeGraph._integrate_decode_samples: seed value + trapezoid
    # area between samples: f(k) = 2k + 1, samples at 0 and 9 -> 1 + 9 * (1 + 19) / 2
    pts = [(0, 1.0), (9, 19.0)]
    assert DecodeGraph._sum_over_indices(pts, 10) == pytest.approx(91.0)
    # tail beyond the last sample is held flat
    assert DecodeGraph._sum_over_indices([(0, 2.0)], 5) == pytest.approx(10.0)
