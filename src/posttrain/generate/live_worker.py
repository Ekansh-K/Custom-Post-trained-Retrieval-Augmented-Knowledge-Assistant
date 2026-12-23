"""Run the pinned gated policy inside a private Kaggle notebook session."""
import json
from pathlib import Path
import sys

import yaml

from posttrain.eval.beir_round import CONFIG_SHA256, SearchPacket, run_round
from posttrain.generate.service import ADAPTER_SHA256, load_generation_service
from posttrain.retrieve.snapshot import file_digest


class LiveSearch(SearchPacket):
    """Pause the planner at each search while the laptop retrieves the next passages."""

    def __init__(self, identity, exchange):
        super().__init__(identity)
        self.exchange = exchange

    def retrieve_hybrid_rerank(self, question, query, *, initial):
        if not initial:
            self.row["followups"][query] = self.exchange({"query": query})["passages"]
        return super().retrieve_hybrid_rerank(question, query, initial=initial)


def main():
    output = sys.stdout
    sys.stdout = sys.stderr

    def send(message):
        print(json.dumps(message, allow_nan=False), file=output, flush=True)

    def exchange(message):
        send(message)
        return json.loads(input())

    root = Path.cwd()
    cfg = yaml.safe_load((root / "configs/generation.hotpot.yaml").read_bytes())
    adapters = [p.parent for p in Path("/kaggle/input").rglob("adapter_model.safetensors")
                if p.stat().st_size < 100_000_000 and file_digest(p) == ADAPTER_SHA256]
    if len(adapters) != 1 or file_digest(adapters[0] / "adapter_config.json") != CONFIG_SHA256:
        send({"error": "adapter"})
        return
    cfg["adapter_dir"] = str(adapters[0])
    path = root / "configs/active.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf8")
    retrieval = LiveSearch({}, exchange)
    generator = load_generation_service(path, retrieval, project_root=root)
    try:
        status = generator.status()
        if not status["ready"]:
            send({"error": status["blockers"][0]["code"]})
            return
        send({"ready": True, "adapter": ADAPTER_SHA256, "config": CONFIG_SHA256})
        for line in sys.stdin:
            packet = json.loads(line)
            retrieval.identity = packet["identity"]
            result, = run_round(packet, retrieval, generator)
            send(result)
    finally:
        generator.close()


if __name__ == "__main__":
    main()
