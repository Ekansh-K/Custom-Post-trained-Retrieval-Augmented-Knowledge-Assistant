import pytest

from posttrain.gpu_probe import PROBE_ORDER, choose_default


FORBIDDEN = (
    "Qwen/Qwen3-4B-Instruct-2507",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
)


def test_probe_order_is_qwen35_only():
    assert "Qwen/Qwen3.5-4B" in PROBE_ORDER
    assert "Qwen/Qwen3.5-9B" in PROBE_ORDER
    assert "Qwen/Qwen3.5-2B" in PROBE_ORDER
    for mid in FORBIDDEN:
        assert mid not in PROBE_ORDER


def test_choose_default_picks_largest_grpo_ok():
    runs = [
        {"model_id": "Qwen/Qwen3.5-4B", "grpo_peak_gb": 22.0, "status": "ok"},
        {"model_id": "Qwen/Qwen3.5-9B", "grpo_peak_gb": 38.0, "status": "ok"},
        {"model_id": "Qwen/Qwen3.5-2B", "grpo_peak_gb": 10.0, "status": "ok"},
    ]
    assert choose_default(runs) == "Qwen/Qwen3.5-9B"


def test_choose_default_falls_back_on_oom():
    runs = [
        {"model_id": "Qwen/Qwen3.5-9B", "status": "oom", "grpo_peak_gb": None},
        {"model_id": "Qwen/Qwen3.5-4B", "status": "oom", "grpo_peak_gb": None},
        {"model_id": "Qwen/Qwen3.5-2B", "status": "ok", "grpo_peak_gb": 10.0},
    ]
    assert choose_default(runs) == "Qwen/Qwen3.5-2B"


def test_choose_default_tie_break_newer_family():
    runs = [
        {"model_id": "Qwen/Qwen3.5-4B", "grpo_peak_gb": 28.0, "status": "ok"},
        {"model_id": "Qwen/Legacy-4B", "grpo_peak_gb": 22.0, "status": "ok"},
    ]
    assert choose_default(runs) == "Qwen/Qwen3.5-4B"


def test_choose_default_ignores_sft_only_without_grpo_peak():
    runs = [
        {
            "model_id": "Qwen/Qwen3.5-27B",
            "grpo_peak_gb": None,
            "status": "ok",
            "grpo_skipped": True,
        },
        {"model_id": "Qwen/Qwen3.5-4B", "grpo_peak_gb": 22.0, "status": "ok"},
    ]
    assert choose_default(runs) == "Qwen/Qwen3.5-4B"


def test_choose_default_raises_when_no_grpo_survivor():
    runs = [
        {"model_id": "Qwen/Qwen3.5-9B", "status": "oom", "grpo_peak_gb": None},
        {"model_id": "Qwen/Qwen3.5-4B", "status": "error", "grpo_peak_gb": None},
        {
            "model_id": "Qwen/Qwen3.5-27B",
            "status": "ok",
            "grpo_peak_gb": None,
            "grpo_skipped": True,
        },
        {"model_id": "Qwen/Qwen3.5-2B", "status": "oom", "grpo_peak_gb": None},
    ]
    with pytest.raises(RuntimeError, match="no model survived GRPO probe"):
        choose_default(runs)
