"""Checkpoint safety for final extraction without a GPU or model weights."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from filelock import FileLock, Timeout
from transformers import AutoTokenizer

from posttrain.eval import beir_extraction as batch
from posttrain.retrieve.snapshot import digest, write_json
from posttrain.rl.trajectory import search_prompt
from test_env_upgrade import DummyTokenizer


@pytest.fixture
def packet(tmp_path, monkeypatch):
    tok = DummyTokenizer()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    rows = []
    for title in ("One", "Two", "Three"):
        docs = [{"title": title, "text": "Fact"}]
        message = {"role": "user", "content": search_prompt("Who?", docs)}
        ids = tok.encode(tok.apply_chat_template([message], enable_thinking=False))
        rows.append({"id": "same-question", "question": "Who?", "passages": docs,
                     "prompt_sha256": digest([ids, [[title, "Fact"]]])})
    identity = {"model": batch.MODEL, "adapter_sha256": batch.ADAPTER_SHA256,
                "adapter_config_sha256": batch.CONFIG_SHA256, "policy": batch.POLICY, "settings": batch.SETTINGS}
    data = {"identity": identity, "rows": rows}
    write_json(tmp_path / "batch/input.json", data)
    write_json(tmp_path / "artifacts/beir_extraction_check.json",
               {"input": "batch/input.json", "packet_sha256": digest(data), "checked": len(rows)})
    return tmp_path


def test_interrupted_replace_resumes_from_last_saved_prompt(packet, monkeypatch):
    output = packet / "batch/scripted.json"
    replace = Path.replace

    def interrupt(path, target):
        if target == output and output.exists():
            raise KeyboardInterrupt
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            batch.run_extraction(packet, scripted=True)
    saved = json.loads(output.read_bytes())
    assert len(saved["results"]) == 1
    assert output.with_suffix(".json.tmp").exists()
    extract = Mock(wraps=batch.extract_row)
    monkeypatch.setattr(batch, "extract_row", extract)
    assert batch.run_extraction(packet, scripted=True, limit=1)["remaining"] == 1
    assert batch.run_extraction(packet, scripted=True)["previous"] == 2
    _, sha, rows = batch.read_inputs(packet)
    assert [c.args[0] for c in extract.call_args_list] == rows[1:]
    assert batch.read_progress(output, sha, rows, "scripted")[:1] == saved["results"]
    monkeypatch.setattr(batch, "extraction_runtime", Mock(side_effect=AssertionError))
    assert batch.run_extraction(packet, scripted=True)["processed"] == 0
    assert not (packet / "batch/qwen.json").exists()


def test_import_prefers_longest_checkpoint_and_never_loads_model(packet, monkeypatch):
    directory, sha, rows = batch.read_inputs(packet)
    results = [{"id": r["id"], "prompt_sha256": r["prompt_sha256"], "answer": str(i), "stop_reason": "answer"}
               for i, r in enumerate(rows)]
    short, complete = packet / "partial.json", packet / "complete.json"
    batch.save_progress(short, "qwen", sha, results[:1])
    batch.save_progress(complete, "qwen", sha, results)
    monkeypatch.setattr(batch, "extraction_runtime", Mock(side_effect=AssertionError))
    info = batch.run_extraction(packet, scripted=False, resume_from=[short], import_only=True)
    assert (info["imported"], info["processed"], info["remaining"]) == (1, 0, 2)
    info = batch.run_extraction(packet, scripted=False, resume_from=[complete, short])
    assert (info["imported"], info["previous"], info["processed"]) == (2, 3, 0)
    output = directory / "qwen.json"
    assert output.read_bytes() == complete.read_bytes()
    assert batch.run_extraction(packet, scripted=False, resume_from=[short])["imported"] == 0
    assert output.read_bytes() == complete.read_bytes()
    assert batch.read_progress(short, sha, rows, "qwen") == results[:1]


def test_import_validates_all_candidates_before_changing_local_progress(packet):
    directory, sha, rows = batch.read_inputs(packet)
    results = [{"id": r["id"], "prompt_sha256": r["prompt_sha256"], "answer": "Ada", "stop_reason": "answer"}
               for r in rows]
    output = directory / "qwen.json"
    batch.save_progress(output, "qwen", sha, results[:1])
    before = output.read_bytes()
    new, other = packet / "new.json", packet / "other.json"
    batch.save_progress(new, "qwen", sha, results)
    for mode, identity, items, error in [
        ("qwen", sha, [results[0], {**results[1], "answer": "Eve"}], "Conflicting"),
        ("qwen", sha, [results[1]], "input order"),
        ("qwen", "old", results, "packet"),
        ("scripted", sha, results, "mode"),
        ("qwen", sha, [{**r, "answer": "checked"} for r in results], "Scripted"),
    ]:
        batch.save_progress(other, mode, identity, items)
        with pytest.raises(ValueError, match=error):
            batch.run_extraction(packet, scripted=False, resume_from=[new, other], import_only=True)
        assert output.read_bytes() == before


def test_import_survives_runtime_failure_before_next_prompt(packet, monkeypatch):
    source = packet / "previous.json"
    directory, sha, rows = batch.read_inputs(packet)
    prior = [{"id": rows[0]["id"], "prompt_sha256": rows[0]["prompt_sha256"],
              "answer": "checked", "stop_reason": "answer"}]
    batch.save_progress(source, "scripted", sha, prior)
    with monkeypatch.context() as patch:
        patch.setattr(batch, "extraction_runtime", Mock(side_effect=RuntimeError("unavailable")))
        with pytest.raises(RuntimeError, match="unavailable"):
            batch.run_extraction(packet, scripted=True, resume_from=[source])
    assert batch.read_progress(directory / "scripted.json", sha, rows, "scripted") == prior
    resumed = batch.run_extraction(packet, scripted=True, limit=1)
    assert resumed["previous"] == resumed["processed"] == resumed["remaining"] == 1
    assert not (directory / "qwen.json").exists()


def test_checkpoint_refuses_mixed_mode_modified_and_duplicate_results(packet):
    output = packet / "batch/scripted.json"
    with FileLock(str(output) + ".lock"), pytest.raises(Timeout):
        batch.run_extraction(packet, scripted=True)
    batch.run_extraction(packet, scripted=True, limit=2)
    state = json.loads(output.read_bytes())
    write_json(packet / "batch/qwen.json", state)
    with pytest.raises(ValueError, match="mode"):
        batch.run_extraction(packet, scripted=False)
    state["results"][0]["answer"] = "changed"
    write_json(output, state)
    with pytest.raises(ValueError, match="Checkpoint"):
        batch.run_extraction(packet, scripted=True)
    state["results"][1] = state["results"][0]
    state["results_sha256"] = digest(state["results"])
    write_json(output, state)
    with pytest.raises(ValueError, match="input order"):
        batch.run_extraction(packet, scripted=True)
    assert json.loads(output.read_bytes()) == state


def test_stale_packet_or_adapter_is_rejected_before_loading(packet):
    path = packet / "batch/input.json"
    data = json.loads(path.read_bytes())
    data["identity"]["adapter_sha256"] = "changed"
    write_json(path, data)
    with pytest.raises(ValueError, match="packet"):
        batch.run_extraction(packet, scripted=True)
    write_json(packet / "artifacts/beir_extraction_check.json",
               {"input": "batch/input.json", "packet_sha256": digest(data), "checked": 3})
    with pytest.raises(ValueError, match="identity"):
        batch.run_extraction(packet, scripted=True)


def test_packaged_extraction_requires_one_matching_adapter(packet, monkeypatch):
    import yaml
    from posttrain.eval import beir_round

    cfg = packet / "configs/generation.hotpot.yaml"
    write_json(cfg, {"adapter_inputs": "mounted"})
    loader = Mock()
    monkeypatch.setattr(batch, "load_generation_service", loader)
    monkeypatch.setattr(beir_round, "file_digest",
                        lambda p: batch.CONFIG_SHA256 if p.suffix == ".json" else batch.ADAPTER_SHA256)
    monkeypatch.setattr(batch, "file_digest", lambda p: batch.CONFIG_SHA256)
    with pytest.raises(ValueError, match="original Gated"):
        with batch.extraction_runtime(packet, False):
            pytest.fail("Missing adapter accepted")
    loader.assert_not_called()
    adapter = packet / "mounted/original"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").touch()
    loader.return_value.status.return_value = {"ready": True}
    with batch.extraction_runtime(packet, False):
        assert yaml.safe_load(loader.call_args.args[0].read_bytes()) == {"adapter_dir": str(adapter)}
    assert json.loads(cfg.read_bytes()) == {"adapter_inputs": "mounted"}
    loader.return_value.model.enable_adapter_layers.assert_called_once()
    loader.return_value.close.assert_called_once()
    (adapter.parent / "adapter_model.safetensors").touch()
    with pytest.raises(ValueError, match="original Gated"):
        with batch.extraction_runtime(packet, False):
            pytest.fail("Ambiguous adapters accepted")


def test_model_path_keeps_checkpoint_on_failure_and_closes_service(packet, monkeypatch):
    write_json(packet / "configs/generation.hotpot.yaml", {"adapter_dir": "adapter"})
    write_json(packet / "adapter/adapter_config.json", {})
    loader = Mock()
    monkeypatch.setattr(batch, "load_generation_service", loader)
    with pytest.raises(ValueError, match="configuration"):
        batch.run_extraction(packet, scripted=False)
    loader.assert_not_called()
    monkeypatch.setattr(batch, "file_digest", lambda path: batch.CONFIG_SHA256)
    service = loader.return_value
    service.status.return_value = {"ready": True}
    service.tokenizer = AutoTokenizer.from_pretrained("dummy")
    turn = Mock(side_effect=[([1], "<answer>Ada</answer>", "tag"), RuntimeError("interrupted")])
    monkeypatch.setattr(batch, "sample_turn", turn)
    with pytest.raises(RuntimeError, match="interrupted"):
        batch.run_extraction(packet, scripted=False)
    service.model.enable_adapter_layers.assert_called_once()
    service.close.assert_called_once()
    results = json.loads((packet / "batch/qwen.json").read_bytes())["results"]
    assert [r["answer"] for r in results] == ["Ada"]
    assert not (packet / "batch/scripted.json").exists()


@pytest.fixture
def scoring(tmp_path):
    a, b = batch.TRIALS
    dev = [{"id": q, "question": q + "?", "answer": ref}
           for q, ref in (("name", "Ada Lovelace"), ("color", "Blue"), ("object", "Star"))]
    runs = [[{"id": q["id"], "gold": q["answer"], "em": int(answer == q["answer"]),
              "response": {"question": q["question"], "answer": answer, "stop_reason": "answer"}}
             for q, answer in zip(dev, answers, strict=True)]
            for answers in (("Ada Lovelace", "Grey", "Star"), ("Ada", "Blue", "Star"))]
    inputs = {}
    for q in dev:
        for trial in batch.TRIALS:
            title = "shared" if q["id"] == "color" else trial
            inputs[q["id"], trial] = (q["question"], ((1,), ((title, "Fact"),)))

    def key(qid, trial):
        return digest(inputs[qid, trial][1])

    matches = {("name", key("name", a)): 1, ("name", key("name", b)): 0}
    inventory = {"runs": [], "trials": {t: {"matched": 1, "needs_generation": 2} for t in batch.TRIALS},
                 "pending": [{"id": q, "prompt_sha256": key(q, ts[0]), "trials": ts}
                             for q, ts in (("color", [a, b]), ("object", [a]), ("object", [b]))]}
    rows = batch.build_inputs(inventory, inputs)
    identity = {"model": batch.MODEL, "adapter_sha256": batch.ADAPTER_SHA256,
                "adapter_config_sha256": batch.CONFIG_SHA256, "policy": batch.POLICY, "settings": batch.SETTINGS}
    packet = {"identity": identity, "rows": rows}
    write_json(tmp_path / "batch/input.json", packet)
    write_json(tmp_path / "artifacts/beir_prompt_reuse.json", inventory)
    write_json(tmp_path / "artifacts/beir_extraction_check.json",
               {"input": "batch/input.json", "packet_sha256": digest(packet), "checked": len(rows),
                "inventory_sha256": digest(inventory)})
    results = [{"id": r["id"], "prompt_sha256": r["prompt_sha256"], "answer": answer,
                "stop_reason": "answer" if answer else "completion_limit"}
               for r, answer in zip(rows, ("Blue", "", "Star"), strict=True)]

    def save(items, mode="qwen"):
        write_json(tmp_path / "batch/qwen.json", {"mode": mode, "packet_sha256": digest(packet),
                                                 "results": items, "results_sha256": digest(items)})

    args = (tmp_path, dev, runs, inventory, inputs, matches)
    return args, results, save, tmp_path / "artifacts/beir_extraction_scores.json"


def test_scoring_pairs_every_question_and_distinguishes_two_prompts(scoring):
    args, results, save, output = scoring
    save(results)
    summary = batch.score_extraction(*args)
    a, b = batch.TRIALS
    assert summary["metrics"]["default"]["exact_matches"] == 2
    assert summary["metrics"][a]["exact_matches"] == 1
    assert summary["metrics"][a]["mean_f1"] == pytest.approx(5 / 9)
    assert summary["metrics"][a]["empty_answers"] == 1
    assert summary["metrics"][b]["exact_matches"] == 3
    assert summary["paired"][0]["a_only"] == 2 and summary["paired"][0]["b_only"] == 1
    assert summary["paired"][2]["delta_count"] == 2
    name, color, obj = [r["predictions"] for r in json.loads(output.read_bytes())["records"]]
    assert name[a]["saved_run"] == 1 and name[b]["saved_run"] == 0
    assert color[a] == color[b] and color[a]["saved_run"] is None
    assert obj[a]["answer"] == "" and obj[b]["answer"] == "Star"


def test_no_scores_for_missing_partial_or_scripted_extraction(scoring):
    args, results, save, output = scoring
    assert batch.score_extraction(*args)["remaining"] == 3
    save(results[:1])
    summary = batch.score_extraction(*args)
    assert summary["remaining"] == 2 and "metrics" not in summary
    save(results, mode="scripted")
    with pytest.raises(ValueError, match="mode"):
        batch.score_extraction(*args)
    save([{**r, "answer": "checked", "stop_reason": "answer"} for r in results])
    with pytest.raises(ValueError, match="Scripted"):
        batch.score_extraction(*args)
    assert not output.exists()


def test_scoring_rejects_bad_keys_references_and_stale_inventory(scoring):
    args, results, save, output = scoring
    save([results[0], results[1], results[1]])
    with pytest.raises(ValueError, match="order"):
        batch.score_extraction(*args)
    save(results)
    with pytest.raises(ValueError, match="assignments"):
        batch.score_extraction(*args[:-1], {})
    args[2][0][0]["gold"] = "Changed"
    with pytest.raises(ValueError, match="development records"):
        batch.score_extraction(*args)
    args[3]["pending"].pop()
    with pytest.raises(ValueError, match="inventory"):
        batch.score_extraction(*args)
    assert not output.exists()
