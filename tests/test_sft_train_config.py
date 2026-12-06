from posttrain.config import load_config


def test_sft_yaml_has_qlora_keys():
    cfg = load_config("configs/sft.yaml")
    assert cfg["lora_r"] == 16
    assert cfg["max_seq_len"] == 2048
    assert cfg["max_steps"] == 400


def test_domain_default_retriever_is_hybrid():
    cfg = load_config("configs/domain.hotpot.yaml")
    assert cfg["retrieval"]["default"] == "hybrid"
