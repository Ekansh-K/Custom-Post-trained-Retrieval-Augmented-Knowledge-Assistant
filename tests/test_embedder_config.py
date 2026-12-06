from posttrain.config import load_config


def test_embedder_yaml():
    cfg = load_config("configs/embedder.yaml")
    assert cfg["base_id"] == "BAAI/bge-small-en-v1.5"
    assert cfg["n_neg"] == 2
