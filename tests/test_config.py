from pathlib import Path
from posttrain.config import load_config


def test_hotpot_config_has_required_keys():
    cfg = load_config(Path("configs/domain.hotpot.yaml"))
    assert cfg["dataset"]["hf_id"] == "hotpotqa/hotpot_qa"
    assert cfg["dataset"]["config"] == "distractor"
    assert cfg["eval"]["n_items"] == 300
    assert cfg["eval"]["n_citation"] == 80
    assert cfg["eval"]["seed"] == 42
    assert cfg["retrieval"]["k"] == 10
    assert cfg["retrieval"]["rrf_k"] == 60
