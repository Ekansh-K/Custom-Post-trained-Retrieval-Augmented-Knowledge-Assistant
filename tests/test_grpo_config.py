from posttrain.config import load_config


def test_grpo_yaml_continues_s1_short_answers():
    cfg = load_config("configs/grpo.yaml")
    assert cfg["s1_adapter"] == "artifacts/s1_sft"
    assert cfg["output_dir"] == "artifacts/s4_grpo"
    assert cfg["num_generations"] == 4
    assert cfg["max_completion_length"] == 64
    assert cfg["lr"] == 5.0e-6
    assert cfg["beta"] == 0.04
