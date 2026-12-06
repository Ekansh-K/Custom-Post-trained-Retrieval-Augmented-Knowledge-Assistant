from posttrain.config import load_config


def test_raft_yaml_continues_s1():
    cfg = load_config("configs/raft.yaml")
    assert cfg["p"] == 0.8
    assert cfg["n_distract"] == 4
    assert cfg["s1_adapter"] == "artifacts/s1_sft"
    assert cfg["output_dir"] == "artifacts/s3_raft"
    assert cfg["max_seq_len"] == 4096
    assert cfg["lr"] == 1.0e-4
    assert cfg["lora_r"] == 16
