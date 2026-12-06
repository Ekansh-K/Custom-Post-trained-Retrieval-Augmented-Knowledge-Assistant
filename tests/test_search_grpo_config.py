from posttrain.config import load_config


def test_search_grpo_yaml():
    cfg = load_config("configs/search_grpo.yaml")
    assert cfg["s4_adapter"] == "artifacts/s4_grpo"
    assert cfg["output_dir"] == "artifacts/s5_search"
    assert cfg["max_extra_hops"] == 2
    assert cfg["num_generations"] == 2
