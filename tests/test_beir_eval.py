import base64
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from posttrain.eval.beir import FullRetrieval, dense_reference, evaluation_suffix, verified_generation
from posttrain.eval.beir_round import CONFIG_SHA256, SearchPacket, run_round
from posttrain.generate.service import ADAPTER_SHA256
from posttrain.retrieve.snapshot import digest
from test_env_upgrade import DummyTokenizer
from test_generation_service import scripted_generation


def cli(script="eval_beir_generation.py"):
    path = Path(__file__).resolve().parents[1] / "scripts" / script
    spec = importlib.util.spec_from_file_location("beir_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_live_overlap_alternates_paths_and_checks_evidence(monkeypatch):
    script = cli("check_beir_overlap.py")
    docs = [{"title": t, "text": "text"} for t in "ABC"]
    calls = []

    def hybrid(question, query, titles=None, *, initial):
        calls.append((question, titles))
        return {"bm25": ["B"], "pool": ["A", "B", "C"], "passages": docs}

    index = SimpleNamespace(hybrid=hybrid, encode=str.upper, dense=lambda v: ([v], [], 0))
    service = SimpleNamespace(env=index, retrieve=lambda q: index.hybrid(q, q, initial=True))
    rows = [{"question": q, "id": q, "passages": docs} for q in ("a", "b")]
    times = iter([0, .125, 1, 1.0625, 2, 2.125, 3, 3.25])
    monkeypatch.setattr(script, "time", SimpleNamespace(perf_counter=lambda: next(times)))
    report = script.summarize(script.compare(service, rows))
    assert calls == [("a", ["A"]), ("a", None), ("b", None), ("b", ["B"])]
    assert index.hybrid is hybrid
    assert report["matching_saved_passages"] == report["concurrent_faster"] == 2
    assert report["median_reduction_percent"] == 50
    assert report["median_paired_saving_ms"] == 93.75
    assert report["by_order"]["serial_first"]["concurrent"]["median_ms"] == 62.5
    assert report["by_order"]["concurrent_first"]["serial"]["median_ms"] == 250


@pytest.mark.parametrize("reverse", [False, True])
def test_padding_comparison_keeps_search_concurrent_and_restores_settings(reverse):
    script = cli("check_beir_overlap.py")
    calls = []
    docs = [{"title": t, "text": "text"} for t in "ABC"]

    def hybrid(question, query, *, initial):
        calls.append((query, index.identity.copy()))
        return {"bm25": ["A"], "pool": list("ABC"), "passages": docs}

    index = SimpleNamespace(hybrid=hybrid, identity={"dense_mode": "exact"})
    service = SimpleNamespace(env=index, retrieve=lambda q: index.hybrid(q, q, initial=True))
    rows = [{"question": q, "id": q, "passages": docs} for q in ("a", "b")]
    order = script.PADDING[::-1] if reverse else script.PADDING
    pairs = script.compare(service, rows, two_pass=True, modes=order)
    original = {"dense_mode": "exact"}
    grouped = {**original, "group_initial_by_length": True}
    first, second = (grouped, original) if reverse else (original, grouped)
    assert calls == [("a", first), ("b", second), ("a", second), ("b", first)]
    assert index.identity == original
    for pair in pairs:
        pair.update(original=100, grouped=80)
    report = script.summarize(pairs, script.PADDING)
    assert report["grouped_faster"] == report["matching_saved_passages"] == 2
    assert report["median_reduction_percent"] == 20
    assert report["by_order"]["grouped_first"]["original"]["median_ms"] == 100


def test_mixed_retrieval_preserves_differences_and_resumes_checked_blocks(tmp_path, monkeypatch):
    script = cli("check_beir_selective_live.py")
    model = SimpleNamespace(score=lambda pairs: None)
    service = SimpleNamespace(env=SimpleNamespace(reranker=model))
    rows = [{"id": q, "question": q} for q in "ab"]
    calls = []

    def measure(current, query, mode):
        calls.append((query, mode))
        current.env.reranker.score(range(20))
        titles = "ABC"
        if mode == "selective":
            current.env.reranker.score(range(8))
            titles = "ACB" if query == "a" else "ABD"
        return {"pool": list(range(20)), "bm25": list(range(60)),
                "passages": [{"title": t, "text": t} for t in titles]}, 90 if mode == "selective" else 100

    monkeypatch.setattr(script, "measure", measure)
    file = tmp_path / "block.json"
    records = script.checkpoint(dict.fromkeys(script.MODES, service), rows, "pipeline", file)
    assert script.checkpoint(None, rows, "pipeline", file) == records
    assert calls == [("a", "default"), ("b", "selective"), ("a", "selective"), ("b", "default")]
    summary = script.summarize(records)
    assert summary["changed_passages"] == summary["fallbacks"] == summary["selective_faster"] == 2
    assert summary["changed_membership"] == 1 and summary["median_reduction_percent"] == 10
    for identity, sample in (("changed", rows), ("pipeline", rows[::-1])):
        with pytest.raises(ValueError, match="Invalid checkpoint"):
            script.checkpoint(None, sample, identity, file)
    saved = json.loads(file.read_bytes())
    saved["records"][0]["rescored"] = 0
    file.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        script.checkpoint(None, rows, "pipeline", file)


def test_mixed_retrieval_rejects_different_candidate_pools(monkeypatch):
    script = cli("check_beir_selective_live.py")
    model = SimpleNamespace(score=lambda pairs: None)
    service = SimpleNamespace(env=SimpleNamespace(reranker=model))

    def measure(current, query, mode):
        current.env.reranker.score(range(20))
        return {"pool": sorted(range(20), reverse=mode == "selective"), "bm25": list(range(60)),
                "passages": [{"title": t} for t in "ABC"]}, 1

    monkeypatch.setattr(script, "measure", measure)
    with pytest.raises(ValueError, match="Candidate lists differ"):
        script.compare_block(dict.fromkeys(script.MODES, service), [{"id": "q", "question": "Q?"}])


def test_two_pass_overlap_separates_repeats_and_pairs_by_question(monkeypatch):
    script = cli("check_beir_overlap.py")
    rows = [{"id": q, "question": q, "passages": [q]} for q in "abcd"]
    calls = []

    def measure(service, query, mode):
        calls.append((query, mode))
        return {"passages": [query]}, len(calls)

    monkeypatch.setattr(script, "measure", measure)
    pairs = script.compare(None, rows, two_pass=True)
    assert calls == [("a", "serial"), ("b", "concurrent"), ("c", "serial"), ("d", "concurrent"),
                     ("a", "concurrent"), ("b", "serial"), ("c", "concurrent"), ("d", "serial")]
    assert [(p["serial"], p["concurrent"]) for p in pairs] == [(1, 5), (6, 2), (3, 7), (8, 4)]
    assert all(p["matches_saved_passages"] for p in pairs)


@pytest.mark.parametrize("two_pass", [False, True])
def test_live_overlap_rejects_changed_candidate_order(monkeypatch, two_pass):
    script = cli("check_beir_overlap.py")
    results = iter([({"pool": pool}, 10) for pool in (["A", "B"], ["B", "A"])])
    monkeypatch.setattr(script, "measure", lambda *args: next(results))
    with pytest.raises(ValueError, match="Searches disagree on dev1"):
        script.compare(None, [{"id": "dev1", "question": "Who?"}], two_pass=two_pass)


def test_combined_queries_count_gains_losses_and_unchanged_cases():
    script = cli("replay_beir_followups.py")
    found = {"title": "Film", "text": "Directed by Ada."}
    other = {"title": "Other", "text": "Unrelated."}
    dev, rows, packets, calls, verified = [], [], {}, [], []
    for qid, baseline, queries in [("gain", [], ["Ada", "Director"]), ("loss", [found], ["Ada"]),
                                   ("unchanged", [found], [])]:
        question = qid + "?"
        dev.append({"id": qid, "question": question,
                    "paragraphs": [{"title": "Film", "sentences": [found["text"]]}],
                    "supporting_facts": [{"title": "Film", "sent_id": 0}]})
        rows.append({"id": qid, "response": {"question": question, "search_queries": queries,
                                             "passages": [other, *baseline]}})
        packets[qid] = {"question": question, "initial": [other] if queries else [other, found],
                        "followups": {query: [other, *baseline] for query in queries}}

    def hybrid(question, query, dense, *, initial, lexical_query):
        assert not initial and lexical_query == dense == query + "\n" + question
        calls.append((question, query))
        return {"passages": [found] if question == "gain?" else [other]}

    index = SimpleNamespace(identity={"index": "test"}, encode=lambda q: q, dense=lambda q: (q, [], 0),
                            hybrid=hybrid, verify_evidence=verified.extend)
    report = {"identity": {"pipeline_fingerprint": digest(index.identity)}, "results": rows}
    comparison = script.compare_queries(index, dev, report, packets)
    assert calls == [("gain?", "Ada"), ("gain?", "Director"), ("loss?", "Ada")]
    assert verified == [found, found, other]
    totals = comparison["totals"]
    assert totals["gained"] == totals["lost"] == 1
    assert totals["complete_before"] == totals["complete_after"] == 2
    assert totals["followup_complete_before"] == totals["followup_complete_after"] == 1
    assert totals["new_titles_before"] == totals["new_titles_after"] == 1
    assert comparison["questions"][0]["combined_titles"] == ["Other", "Film"]
    packets["gain"]["initial"] = [found]
    with pytest.raises(ValueError, match="Saved passages"):
        script.compare_queries(index, dev, report, packets)


def test_skip_seen_preserves_original_evidence_across_both_searches():
    script = cli("replay_beir_followups.py")

    def docs(titles):
        return [{"title": t, "text": "Fact " + t} for t in titles]

    # Duplicates in the first search bring F forward from the second search.
    rankings = {"first": docs("ADBECF"), "second": docs("FGHADI")}
    saved = {"id": "q", "question": "Who?", "initial": docs("ABC"),
             "followups": {q: ranked[:3] for q, ranked in rankings.items()}}
    gold = {"id": "q", "question": "Who?", "paragraphs": [{"title": "I", "sentences": ["Fact I"]}],
            "supporting_facts": [{"title": "I", "sent_id": 0}]}
    response = {"question": "Who?", "search_queries": ["first", "second"], "passages": docs("ABCDFGH")}
    calls, verified = [], []

    def rank(question, query, dense, *, initial):
        assert not initial and question == "Who?" and dense == query
        calls.append(query)
        return [], [], rankings[query]

    index = SimpleNamespace(identity={"passages_returned": 3}, encode=lambda q: q, dense=lambda q: (q, [], 0),
                            rank_hybrid=rank, verify_evidence=verified.extend)
    report = {"identity": {"pipeline_fingerprint": digest(index.identity)},
              "results": [{"id": "q", "response": response}]}
    result = script.compare_queries(index, [gold], report, {"q": saved}, skip_seen=True)
    assert calls == ["first", "second"]
    assert verified == docs("DEFGHI")
    assert result["totals"]["gained"] == 1 and result["totals"]["lost"] == 0
    assert result["totals"]["searches_with_replacements"] == 2
    assert result["questions"][0]["unseen_titles"] == list("ABCDEFGHI")
    assert result["questions"][0]["selected_ranks"] == [[2, 4, 6], [2, 3, 6]]

    calls.clear()
    assert script.unseen_searches(index, "Who?", ["second"], saved) == (docs("FGH"), [[1, 2, 3]])
    assert calls == []
    rankings["first"] = docs("ADB")
    with pytest.raises(ValueError, match="Insufficient"):
        script.unseen_searches(index, "Who?", ["first"], saved)
    rankings["first"] = docs("DABECF")
    with pytest.raises(ValueError, match="results changed"):
        script.unseen_searches(index, "Who?", ["first"], saved)


def test_followup_replay_rejects_changed_inputs(tmp_path):
    script = cli("replay_beir_followups.py")
    initial = tmp_path / "data/indexes/beir_hotpot_v1/development/initial.json"
    initial.parent.mkdir(parents=True)
    initial.write_text('{"rows": []}')
    key = digest([])
    identity = {"initial_sha256": key}
    packet = {"identity": identity, "rows": [{"id": "q", "followups": {}}]}
    report = {"identity": identity, "runs": [{"packet_sha256": digest(packet)}]}
    path = tmp_path / "scratch/full-beir/rounds" / key[:16] / "1/input.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"packet": packet}))
    assert script.saved_inputs(tmp_path, report) == ([], {"q": packet["rows"][0]})
    packet["rows"][0]["followups"]["changed"] = []
    path.write_text(json.dumps({"packet": packet}))
    with pytest.raises(ValueError, match="Unverified search packet"):
        script.saved_inputs(tmp_path, report)
    initial.write_text('{"rows": [{}]}')
    with pytest.raises(ValueError, match="Initial rankings changed"):
        script.saved_inputs(tmp_path, report)


def test_followup_replay_tracks_each_missing_title_once_and_verifies_order():
    script = cli("replay_beir_followups.py")
    docs = [{"title": str(n), "text": "Other"} for n in range(3)]
    question = "Who?"
    queries = ["Director", "Cast"]
    calls = []

    def hybrid(q, query, dense, *, initial):
        calls.append((q, query, initial))
        return {"bm25": ["Film"], "pool": ["Film"] if query == "Director" else [], "passages": docs}

    index = SimpleNamespace(identity={"index": "test"}, encode=lambda q: q,
                            dense=lambda q: (["Ada"], [], 0), hybrid=hybrid)
    first = {"id": "q", "question": question, "pool": [], "bm25": ["Ada"], "exact": []}
    saved = {"id": "q", "question": question, "followups": {q: docs for q in queries}}
    titles = ["Film", "Ada", "Missing"]
    gold = {"id": "q", "question": question, "answer": "Ada",
            "paragraphs": [{"title": t, "sentences": ["Fact"]} for t in titles],
            "supporting_facts": [{"title": t, "sent_id": 0} for t in titles]}
    response = {"question": question, "answer": "Other", "passages": docs, "search_queries": queries}
    report = {"identity": {"pipeline_fingerprint": digest(index.identity)},
              "results": [{"id": "q", "gold": "Ada", "response": response}]}
    result = script.trace(index, [gold], report, [first], {"q": saved})
    assert calls == [(question, query, False) for query in queries]
    assert result["totals"]["first_found_on_followup"] == 1
    assert result["totals"]["verified_passages"] == 6
    assert result["best_stage_all_searches"] == {
        "outside_top_three": 1, "outside_fusion_pool": 1, "absent_from_both_searches": 1}
    assert [r["pool"] for r in result["questions"][0]["missing_title_ranks"]["Film"]] == [None, 1, None]
    saved["followups"]["Cast"] = docs[::-1]
    with pytest.raises(ValueError, match="passages changed"):
        script.replay(index, question, queries, saved)
    with pytest.raises(ValueError, match="queries"):
        script.replay(index, question, ["Unexpected"], saved)
    response["search_queries"] = []
    saved["followups"] = {}
    no_followup = script.trace(index, [gold], report, [first], {"q": saved})
    assert no_followup["best_stage_followups_only"] == {}
    assert no_followup["totals"]["verified_searches"] == 0
    assert no_followup["best_stage_all_searches"]["absent_from_both_searches"] == 2
    index.identity.clear()
    with pytest.raises(ValueError, match="Retrieval settings"):
        script.trace(index, [gold], report, [first], {"q": saved})


def test_extended_initial_checks_pool_membership_order_and_duplicates():
    script = cli("compare_beir_evidence.py")
    titles = [f"Title {i}" for i in range(20)]
    row = {"pool": titles[::-1], "passages": [{"title": t} for t in titles[:3]]}
    assert script.validated_titles(row, {"rrf20": titles}) == titles[:5]
    for ranking in (titles[:3][::-1] + titles[3:], titles[:-1] + ["Unknown"], titles[:-1] + [titles[0]]):
        with pytest.raises(ValueError, match="default pool"):
            script.validated_titles(row, {"rrf20": ranking})


def test_extraction_batch_keeps_shared_input_once_and_labels_outside_packet(tmp_path):
    script = cli("compare_beir_evidence.py")
    tokenizer = DummyTokenizer()
    docs = [{"title": name, "text": "Fact"} for name in ("Book", "Author")]
    key = script.prompt_key(tokenizer, "Who?", docs)
    inputs = {("q", name): ("Who?", key) for name in script.TRIALS}
    inventory = {"model": script.MODEL, "adapter_sha256": script.ADAPTER_SHA256,
                 "adapter_config_sha256": script.CONFIG_SHA256, "policy": script.POLICY,
                 "settings": script.SETTINGS, "trials": {name: {"needs_generation": 1} for name in script.TRIALS},
                 "pending": [{"id": "q", "prompt_sha256": digest(key), "trials": list(script.TRIALS)},
                             {"id": "unrelated", "prompt_sha256": "unused", "trials": ["initial_40_3"]}]}
    (tmp_path / "artifacts").mkdir()
    source = tmp_path / "artifacts/beir_prompt_reuse.json"
    source.write_text(json.dumps(inventory))
    report = script.prepare_extraction(tmp_path, inventory, inputs, tokenizer)
    packet = json.loads((tmp_path / report["input"]).read_bytes())
    assert digest(packet) == report["packet_sha256"]
    assert report["shared"] == report["checked"] == 1
    assert report["total_tokens"] == len(key[0])
    assert packet["rows"] == [{"id": "q", "question": "Who?", "passages": docs, "prompt_sha256": digest(key)}]
    packet["rows"][0]["passages"].reverse()
    with pytest.raises(ValueError, match="prompt or answer budget"):
        script.dry_run(packet["rows"], tokenizer)
    packet["rows"][0]["gold"] = "Ada"
    with pytest.raises(ValueError, match="input fields"):
        script.dry_run(packet["rows"], tokenizer)
    source.write_text("{}")
    with pytest.raises(ValueError, match="inventory differs"):
        script.prepare_extraction(tmp_path, inventory, inputs, tokenizer)


def test_extraction_batch_rejects_stale_duplicate_and_incomplete_mappings():
    script = cli("compare_beir_evidence.py")
    key = ((10, 20), (("Book", "Fact"),))
    inputs = {("q", name): ("Who?", key) for name in script.TRIALS}
    item = {"id": "q", "prompt_sha256": digest(key), "trials": list(script.TRIALS)}
    inventory = {"pending": [item], "trials": {name: {"needs_generation": 1} for name in script.TRIALS}}
    with pytest.raises(ValueError, match="missing trial"):
        script.build_inputs(inventory, {})
    with pytest.raises(ValueError, match="Incomplete"):
        script.build_inputs({**inventory, "pending": []}, inputs)
    with pytest.raises(ValueError, match="Duplicate"):
        script.build_inputs({**inventory, "pending": [item, item]}, inputs)
    inputs["q", script.TRIALS[1]] = ("Who?", ((99,), key[1]))
    with pytest.raises(ValueError, match="differs from replay"):
        script.build_inputs(inventory, inputs)


def test_prompt_reuse_checks_model_adapter_and_pipeline():
    script = cli("compare_beir_evidence.py")
    response = {"model": script.MODEL, "policy": script.POLICY, "index_fingerprint": "index",
                "pipeline_fingerprint": digest(["pipeline", script.MODEL, script.ADAPTER_SHA256, script.SETTINGS])}
    report = {"identity": {"pipeline_fingerprint": "pipeline", "index_fingerprint": "index"},
              "model": script.MODEL, "policy": script.POLICY, "adapter_sha256": script.ADAPTER_SHA256,
              "adapter_config_sha256": script.CONFIG_SHA256, "results": [{"response": response}]}
    script.check_extractor(report)
    for field in ("model", "adapter_sha256", "adapter_config_sha256", "policy"):
        with pytest.raises(ValueError, match="extractor identity"):
            script.check_extractor({**report, field: "changed"})
    response["pipeline_fingerprint"] = "changed"
    with pytest.raises(ValueError, match="pipeline"):
        script.check_extractor(report)


def test_reuse_groups_unseen_prompts_and_rejects_conflicts_and_fallbacks():
    script = cli("compare_beir_evidence.py")
    audit = {"saved_unique": 0, "saved_repeated": 0, "conflicts": 0, "trials": {}, "pending": []}

    def answer(name, reason="answer"):
        return {"id": "q", "em": int(name == "Ada"), "response": {"answer": name, "abstained": False,
                "stop_reason": reason, "search_queries": ["Next"]}}

    rows = [answer("Eve"), answer("Ada", "answer_after_limit"), answer("Ada", "answer_after_limit")]
    matches = {}
    script.record_reuse(audit, rows, ["base", "hit", "hit"],
                        {"wide": "hit", "a": "new", "b": "new", "initial_20_5": "hit"}, matches)
    assert matches == {("q", digest("hit")): 1}
    assert audit["saved_repeated"] == 1 and audit["saved_unique"] == 2
    assert audit["trials"]["wide"]["gains"] == 1
    assert audit["trials"]["wide"]["same_as_default"] == 0
    assert audit["trials"]["a"]["needs_generation"] == 1
    assert [r["trials"] for r in audit["pending"]] == [["a", "b"]]
    rows[2] = answer("Eve")
    rows[0] = answer("Eve", "malformed")
    matches = {}
    script.record_reuse(audit, rows, ["base", "hit", "hit"],
                        {"wide": "hit", "default": "base", "initial_40_5": "hit"}, matches)
    assert matches == {}
    assert audit["conflicts"] == 1
    assert [r["reason"] for r in audit["pending"]] == ["unseen", "conflict", "ineligible"]
    assert audit["trials"]["wide"]["matched"] == audit["trials"]["wide"]["needs_generation"] == 1
    assert audit["trials"]["default"]["matched"] == 0


def test_prompt_key_requires_identical_tokens_and_ordered_text():
    script = cli("compare_beir_evidence.py")
    docs = [{"title": t, "text": "Fact"} for t in ("Book", "Bio")]
    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: "same", encode=lambda *a, **kw: [1])
    key = script.prompt_key(tokenizer, "Who?", docs)
    assert key != script.prompt_key(tokenizer, "Who?", docs[::-1])
    tokenizer.encode = lambda *a, **kw: [2]
    assert key != script.prompt_key(tokenizer, "Who?", docs)


def test_final_prompt_counts_distinguish_truncation_from_answer_space():
    script = cli("compare_beir_evidence.py")
    limit = script.SETTINGS["max_context"]
    room = limit - script.SETTINGS["extractor_tokens"]
    lengths = [room, room + 1, limit - 1, limit]
    stats = script.prompt_stats(lengths)
    assert stats["total"] == sum(lengths)
    assert stats["truncated"] == 1
    assert stats["over_answer_budget"] == 3


def test_extended_initial_replays_default_followups_after_extra_results():
    script = cli("compare_beir_evidence.py")
    docs = [{"title": str(i), "text": f"Fact {i}"} for i in range(6)]
    gold = {"id": "q", "question": "Who?", "answer": "Ada",
            "paragraphs": [{"title": str(i), "sentences": [f"Fact {i}"]} for i in (4, 5)],
            "supporting_facts": [{"title": str(i), "sent_id": 0} for i in (4, 5)]}
    packet = {"id": "q", "question": "Who?", "initial": docs[:3], "followups": {"next": [docs[5]]}}
    row = {"id": "q", "gold": "Ada", "em": 0, "response": {"answer": "Eve", "question": "Who?",
           "passages": docs[:3] + [docs[5]], "search_queries": ["next"], "abstained": False, "stop_reason": "answer"}}
    runs, saved = [[row]] * 3, [{"q": packet}] * 3
    tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: messages[0]["content"],
                                encode=lambda text, **kwargs: text.split())
    result = script.compare([gold], runs, saved, initial={"q": docs[:5]}, tokenizer=tokenizer)
    trials = result["fixed_followups"]
    assert trials["initial_20_4"]["complete"] == 0
    assert trials["initial_20_5"]["gains_on_misses"] == 1
    assert trials["initial_20_5"]["passages"] == 6
    assert result["reuse"]["trials"]["default"]["same_as_default"] == 1
    assert result["reuse"]["unique_pending"] == 2
    lengths = result["final_prompt_tokens"]
    assert lengths["default"]["total"] < lengths["initial_20_4"]["total"] < lengths["initial_20_5"]["total"]
    with pytest.raises(ValueError, match="preserve"):
        script.compare([gold], runs, saved, initial={"q": docs[1:]})


def test_evidence_replay_retains_default_queries_and_checks_budget(monkeypatch):
    script = cli("compare_beir_evidence.py")
    monkeypatch.setattr(script, "LIMIT", 2)
    gold = {"id": "q", "question": "Who?", "answer": "Ada",
            "paragraphs": [{"title": t, "sentences": ["Fact"]} for t in ("Bio", "Book")],
            "supporting_facts": [{"title": t, "sent_id": 0} for t in ("Bio", "Book")]}
    bio, book, other = [{"title": t, "text": "Fact"} for t in ("Bio", "Book", "Other")]

    def run(first, query, more, exact=False):
        response = {"question": "Who?", "answer": "Ada" if exact else "Eve",
                    "passages": [first, more[0]], "search_queries": [query]}
        return ([{"id": "q", "gold": "Ada", "em": int(exact), "response": response}],
                {"q": {"id": "q", "question": "Who?", "initial": [first], "followups": {query: more}}})

    base = run(other, "first", [book])
    alt = run(other, "first", [{"title": "Third", "text": "Fact"}, bio], True)
    wider = run(bio, "changed", [other])
    runs, packets = zip(base, alt, wider)
    result = script.compare([gold], runs, packets)
    assert result["totals"]["initial"] == 1
    assert result["totals"]["complete_in_any_run"] == 0
    assert result["totals"]["exact_in_any_run"] == 1
    assert result["totals"]["exact_and_complete_in_same_run"] == 0
    assert result["fixed_followups"]["initial_40_5"]["gains_on_misses"] == 1
    assert result["fixed_followups"]["append_40_5"]["sentences_lost_to_limit"] == 1
    assert result["fixed_followups"]["append_40_5"]["complete"] == 0

    for query, source in (("first", "same_query"), ("changed", "new_query")):
        result = script.compare([gold], *zip(base, alt, run(book, query, [bio])))
        assert result["incomplete_misses"][0]["source"] == source
    result = script.compare([gold], *zip(base, alt, base))
    assert result["totals"]["incomplete"] == 1
    assert result["totals"]["complete_before_any_cap"] == 1
    # A repeated title can become essential after changing the initial search.
    repeated = run(book, "first", [book, other])
    repeated[0][0]["response"]["passages"] = [book, other]
    result = script.compare([gold], *zip(repeated, alt, wider))
    assert result["fixed_followups"]["initial_40_5"]["complete"] == 1
    packets[0]["q"]["initial"] = [bio]
    with pytest.raises(ValueError, match="Reconstructed passages"):
        script.compare([gold], runs, packets)


def test_answer_mentions_match_phrases_within_individual_fields():
    script = cli("review_beir_misses.py")
    docs = [{"title": "Ann Lee", "text": "Writer"},
            {"title": "Ann", "text": "Lee wrote it."},
            {"title": "Play", "text": "Written by ANN\nLee."},
            {"title": "Notes", "text": "Joann Lee and Ann Lees"}]
    assert script.answer_mentions("Ann Lee", docs) == ["Ann Lee", "Play"]
    assert script.answer_mentions("", docs) == []
    assert not script.answer_mentions("17.4", [{"title": "Distance", "text": "17x4 or 117.4"}])


def test_answer_switches_compare_complete_pairs_and_count_each_question_once():
    script = cli("review_beir_misses.py")
    gold = {"id": "q", "question": "Who?", "answer": "Ada",
            "paragraphs": [{"title": "Bio", "sentences": ["Ada wrote it."]}],
            "supporting_facts": [{"title": "Bio", "sent_id": 0}]}
    initial = {"id": "q", "question": "Who?"}

    def run(answer, text, extra):
        docs = [{"title": "Bio", "text": text}, {"title": "Cast", "text": "Eve acted."}, *extra]
        return [{"id": "q", "gold": "Ada", "em": int(answer == "Ada"),
                 "response": {"question": "Who?", "answer": answer, "passages": docs}}]

    hit = run("Ada", "Ada wrote it.", [])
    miss = run("Eve", "Ada wrote it.", [{"title": "Eve", "text": "Actor"}])
    other = run("Other", "Ada wrote it. Other facts.", [])
    gap = run("Eve", "Missing.", [])
    result = script.review([gold], [initial], [hit, miss, other, gap])["complete_evidence"]
    assert result["questions_switching_exact_match"] == 1
    assert result["pairs"][0] == {"runs": [0, 1], "complete_in_both": 1,
                                  "gains": 0, "losses": 1, "different_misses": 0}
    assert result["pairs"][2]["complete_in_both"] == 0
    assert result["pairs"][3]["different_misses"] == 1
    first, second = result["switches"][0]["comparisons"]
    assert first["same_support_passages"] and first["shared_mentions"] == ["Cast"]
    assert first["miss_only_mentions"] == ["Eve"]
    assert not second["same_support_passages"] and second["miss_only_mentions"] == ["Bio"]
    assert not second["shared_mentions"]
    miss[0]["response"]["search_queries"] = []
    reverse = script.review([gold], [initial], [miss, hit])["complete_evidence"]
    assert reverse["pairs"][0]["gains"] == 1
    assert reverse["switches"][0]["comparisons"][0] == {**first, "exact_run": 1, "miss_run": 0}


def test_miss_review_keeps_initial_ranking_separate_from_final_support():
    script = cli("review_beir_misses.py")
    titles = ["Returned", "Truncated", "Reranked", "Lexical", "Dense", "Absent"]
    gold = {"id": "q", "question": " Who? ", "answer": "Ada",
            "paragraphs": [{"title": t, "sentences": ["Fact", "Detail"]} for t in titles],
            "supporting_facts": [{"title": t, "sent_id": i} for t in titles for i in range(2)]}
    initial = {"id": "q", "question": "Who?", "bm25": ["Lexical", "Reranked"],
               "exact": ["Dense"], "pool": ["Reranked"]}
    response = {"answer": "Other", "question": "Who?", "search_queries": ["Follow-up"],
                "passages": [{"title": "Returned", "text": "Fact Detail"}, {"title": "Truncated", "text": "Fact"}]}
    row = {"id": "q", "gold": "Ada", "em": 0, "response": response}
    improved = {**row, "em": 1, "response": {**response, "answer": "Ada"}}
    result = script.review([gold], [initial], [[row], [improved], [improved]])
    assert result["totals"]["incomplete_exact_in_any_variant"] == 1
    assert result["complete_evidence"]["questions_switching_exact_match"] == 0
    assert result["totals"]["incomplete_without_followup"] == 0
    assert result["misses"][0]["initial_stage_by_missing_title"] == {
        "Truncated": "title_present_sentence_missing", "Reranked": "outside_top_three",
        "Lexical": "outside_fusion_pool", "Dense": "outside_fusion_pool", "Absent": "absent_from_both_searches"}
    assert result["initial_stage_counts_by_question_and_title"]["outside_fusion_pool"] == 2
    prior = {"id": "q", "question": "Who?", "reference": "Ada", "answer": "Other", "review": "example"}
    single = {**gold, "supporting_facts": gold["supporting_facts"][:2]}
    matched = script.review([single], [initial], [[row]] * 3, [prior])
    assert matched["previous_review_of_same_miss_with_complete_support"] == {"example": 1}
    changed = script.review([single], [initial], [[row]] * 3, [{**prior, "answer": "Different"}])
    assert changed["misses"][0]["previous_review"] is None
    assert changed["previous_review_of_same_miss_with_complete_support"] == {"no_matching_review": 1}
    with pytest.raises(ValueError, match="Saved answer"):
        script.review([gold], [initial], [[row], [{**improved, "id": "other"}]])
    with pytest.raises(ValueError, match="shorter"):
        script.review([gold], [initial], [[row], []])


def test_verified_generation_checks_saved_file_and_scope(tmp_path):
    from posttrain.retrieve.snapshot import file_digest, write_json

    root = tmp_path / "artifacts"
    root.mkdir()
    report = root / "beir_generation_development_rrf40.json"
    record = root / "beir_generation_rrf40_check.json"
    write_json(report, {"complete": True, "reserved_final_test_executed": True})
    write_json(record, {"report_sha256": file_digest(report)})
    with pytest.raises(ValueError, match="development report"):
        verified_generation(tmp_path, 40)
    write_json(report, {})
    with pytest.raises(ValueError, match="differ"):
        verified_generation(tmp_path, 40)


@pytest.mark.parametrize("width, count, suffix", [
    (20, 3, ""), (40, 3, "_rrf40"), (20, 5, "_top5"), (40, 5, "_rrf40_top5")
])
def test_hybrid_uses_selected_width_for_initial_and_followup(width, count, suffix):
    assert evaluation_suffix(width, count) == suffix
    titles = [str(i) for i in range(60)]
    index = object.__new__(FullRetrieval)
    index.identity = {"rrf_constant": 60, "rerank_candidates": width, "passages_returned": count}
    index.order = {t: i for i, t in enumerate(titles)}
    lexical = []

    def search(query, limit):
        lexical.append(query)
        return [(t, 1) for t in titles]

    index.bm25 = SimpleNamespace(search=search)
    index.fetch = lambda pool: [{"title": t, "text": "body"} for t in pool]
    calls = []

    def score(pairs):
        calls.append(pairs)
        return list(range(len(pairs))), {}

    index.reranker = SimpleNamespace(score=score)
    for initial, query in [(True, "Who?"), (False, "Ada")]:
        result = index.hybrid("Who?", query, titles, initial=initial)
        assert result["pool"] == titles[:width]
        assert [p["title"] for p in result["passages"]] == titles[width-count:width][::-1]
        assert len(calls[-1]) == width
        assert calls[-1][0][0] == ("Who?" if initial else "Who?\nSearch query: Ada")
    index.hybrid("Who?", "Ada", titles, initial=False, lexical_query="Ada\nWho?")
    assert lexical == ["Who?", "Ada", "Ada\nWho?"]
    assert calls[-1] == calls[-2]


@pytest.mark.parametrize("width, count", [(20, 3), (40, 5)])
def test_generation_rejects_mislabeled_rerank_run(tmp_path, monkeypatch, width, count):
    module = cli()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "development", lambda root: [])
    monkeypatch.setattr(module.sys, "argv", ["eval_beir_generation.py", "--rerank-candidates", "40"])
    identity = {"dev_sha256": module.DEV_SHA256,
                "retrieval": {"rerank_candidates": width, "passages_returned": count}}
    report = {"identity": identity, "fingerprint": digest(identity), "rows_sha256": digest([])}
    module.write_json(tmp_path / "data/indexes/beir_hotpot_v1/development/initial_rrf40.json",
                      {"report": report, "rows": []})
    module.write_json(tmp_path / "artifacts/beir_retrieval_development_rrf40.json", report)
    with pytest.raises(ValueError, match="Initial retrieval results"):
        module.main()
    assert not (tmp_path / "scratch").exists()


def test_five_passage_searches_preserve_the_nine_source_answer_limit():
    module = cli()
    identity = {"index_fingerprint": "index", "pipeline_fingerprint": "top5"}
    retrieval = SearchPacket(identity)
    docs = [{"title": str(i), "text": f"Evidence {i}"} for i in range(10)]
    row = {"id": "1", "question": "Film birth year?", "initial": docs[:5], "followups": {"Ada": docs[5:]}}
    packet = {"identity": identity, "rows": [row]}
    generator, policy = scripted_generation(retrieval)
    results = run_round(packet, retrieval, generator)
    restored = module.restore_answer(row, results[0], identity)
    assert [p["title"] for p in restored["passages"]] == [str(i) for i in range(9)]
    assert restored["search_queries"] == ["Ada"]
    assert policy.history == [False, True, True]


def test_pool_replay_scores_each_title_once_and_preserves_ties():
    module = cli("check_beir_pools.py")
    titles = [f"doc{i}" for i in range(80)]
    order = {t: i for i, t in enumerate(titles)}
    docs = {t: f"text{i}" for i, t in enumerate(titles)}
    row = {"question": "Which?", "bm25": titles[:60], "exact": titles[20:40] + titles[60:] + titles[:20]}
    row["pool"] = module.rrf_fuse([row["bm25"], row["exact"]], order)
    calls = []

    class Model:
        def score(self, pairs):
            calls.append(pairs)
            return [1.0] * len(pairs), {}

    result = module.rank_pools(row, docs, order, Model())
    assert result["rrf20"] == row["pool"] == result["rrf40"][:20]
    assert result["dense20"] == row["exact"][:20]
    assert result["rrf20_plus_dense20"] == list(dict.fromkeys(row["pool"] + row["exact"][:20]))
    assert calls[0] == [["Which?", f"{t} {docs[t]}"] for t in row["pool"]]
    assert sum(map(len, calls)) == len(set().union(*result.values()))
    with pytest.raises(ValueError, match="fusion order"):
        module.pools({**row, "pool": row["pool"][::-1]}, order)


def test_pool_comparison_counts_sentences_and_paired_changes():
    module = cli("check_beir_pools.py")
    dev = [{"id": t, "gold_titles": [t], "paragraphs": [{"title": t, "sentences": ["Fact."]}],
            "supporting_facts": [{"title": t, "sent_id": 0}]} for t in "abc"]
    rankings = [{"trial": list("bcda")}, {"trial": list("abcd")}, {"trial": list("cbad")}]
    trial = module.summarize(rankings, dev, {"a": "Fact.", "b": "Other.", "c": "Fact.", "d": ""},
                             {"a"})["trial"]
    assert trial["top3"]["all_support_titles_found"] == pytest.approx(2 / 3)
    assert trial["top3"]["complete_evidence"] == 1
    assert trial["top3"]["gained"] == trial["top3"]["lost"] == 1
    assert trial["top5"]["complete_evidence"] == 2
    assert trial["top5"]["lost"] == 0


def test_reference_merges_cross_shard_ties_in_source_order():
    vectors = np.array([[1, 0], [0, 1], [1, 1], [1, 2], [0, 2]], dtype=np.float32)
    positions, scores = dense_reference([(0, vectors[:2]), (2, vectors[2:4]), (4, vectors[4:])],
                                         np.eye(2, dtype=np.float32), 3)
    np.testing.assert_array_equal(positions, [[0, 2, 3], [3, 4, 1]])
    np.testing.assert_array_equal(scores, [[1, 1, 1], [2, 2, 1]])


def test_pending_search_never_counts_as_answer_and_uses_real_gating(tmp_path):
    module = cli()
    identity = {"index_fingerprint": "test", "pipeline_fingerprint": "test2"}
    retrieval = SearchPacket(identity)
    row = {"id": "1", "question": "Film birth year?", "initial": [{"title": "Film", "text": "Ada"}],
           "followups": {}}
    packet = {"identity": identity, "rows": [row]}
    model, policy = scripted_generation(retrieval)
    assert run_round(packet, retrieval, model) == [{"id": "1", "requested": "Ada"}]
    assert policy.enabled
    row["followups"]["Ada"] = [{"title": "Ada", "text": "Born 1970."}]
    generator, policy = scripted_generation(retrieval)
    results = run_round(packet, retrieval, generator)
    assert policy.history == [False, True, True]
    saved = {"packet": packet, "package_sha256": "package"}
    report = {"packet_sha256": digest(packet), "package_sha256": "package", "adapter_sha256": ADAPTER_SHA256,
              "adapter_config_sha256": CONFIG_SHA256, "runtime": {"cuda_devices": [{}, {}]}, "results": results}
    answers, pending = module.validate_round(saved, report)
    assert not pending and answers["1"]["answer"] == "1970"
    assert [p["title"] for p in answers["1"]["passages"]] == ["Film", "Ada"]
    for key in ["adapter_config_sha256", "adapter_sha256", "package_sha256", "packet_sha256"]:
        with pytest.raises(ValueError):
            module.validate_round(saved, {**report, key: "different"})
    wrong = deepcopy(report)
    wrong["results"][0]["evidence_sha256"] = "different"
    with pytest.raises(ValueError):
        module.validate_round(saved, wrong)
    module.package(packet, tmp_path)
    code = (tmp_path / "beir-round.py").read_text(encoding="utf8")
    import ast
    encoded = code.split("data = base64.b64decode(", 1)[1].split(")", 1)[0]
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(ast.literal_eval("(" + encoded + ")")))) as z:
        assert json.loads(z.read("packet.json")) == packet
        assert all(not name.startswith(("data/", "checkpoints/", "artifacts/")) for name in z.namelist())
        assert "src/posttrain/eval/beir_round.py" in z.namelist()


def test_portable_extractor_keeps_only_verified_inputs_and_detects_tampering(tmp_path, monkeypatch):
    import ast
    import hashlib
    import subprocess
    import sys

    from posttrain.generate.service import MODEL, POLICY, SETTINGS
    from posttrain.retrieve.snapshot import write_json

    module = cli()
    packet = {"identity": {"model": MODEL, "policy": POLICY, "adapter_sha256": ADAPTER_SHA256,
                           "adapter_config_sha256": CONFIG_SHA256, "settings": SETTINGS},
              "rows": [{"id": "q", "prompt_sha256": "key", "question": "Who?",
                        "passages": [{"title": "Film", "text": "A biography."}]}]}
    write_json(tmp_path / "batch/input.json", packet)
    write_json(tmp_path / "batch/scripted.json", {"answer": "private"})
    write_json(tmp_path / "artifacts/beir_extraction_check.json",
               {"input": "batch/input.json", "packet_sha256": digest(packet), "checked": 1})
    summary = module.package_extraction(tmp_path)
    folder = tmp_path / "batch/portable"
    script = (folder / "beir-extraction.py").read_text(encoding="utf8")
    notebook = json.loads((folder / "beir-extraction.ipynb").read_bytes())
    assert script == "".join(notebook["cells"][0]["source"])
    assert not notebook["cells"][0]["outputs"]
    encoded = script.split("data = base64.b64decode(", 1)[1].split(")", 1)[0]
    archive = base64.b64decode(ast.literal_eval("(" + encoded + ")"))
    assert hashlib.sha256(archive).hexdigest() == summary["package_sha256"]
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        assert json.loads(z.read("packet.json")) == packet
        assert set(n for n in z.namelist() if not n.endswith(".py")) == {
            "packet.json", "configs/generation.hotpot.yaml", "artifacts/beir_extraction_check.json"}
        assert "scripts/run_beir_extraction.py" in z.namelist()
        assert json.loads(z.read("artifacts/beir_extraction_check.json"))["packet_sha256"] == digest(packet)
    assert module.package_extraction(tmp_path) == summary
    with pytest.raises(ValueError, match="checksum mismatch"):
        exec(script.replace(summary["package_sha256"], "bad"), {})

    # Exercise the notebook launcher without installing packages or starting model inference.
    mounted = tmp_path / "input"
    work = tmp_path / "working"
    work.mkdir()
    for name in ("one/qwen.json", "two/qwen.json", "one/scripted.json"):
        write_json(mounted / name, {})
    calls = []
    monkeypatch.setattr(subprocess, "check_call", lambda cmd, **kwargs: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", ["notebook"])
    exec(script.replace('Path("/kaggle/input")', f"Path({str(mounted)!r})")
               .replace('Path("/kaggle/working")', f"Path({str(work)!r})"), {})
    assert calls[-1][-5:] == ["--qwen", "--resume-from", str(mounted / "one/qwen.json"),
                             "--resume-from", str(mounted / "two/qwen.json")]
    packet["rows"][0]["answer"] = "private"
    write_json(tmp_path / "batch/input.json", packet)
    with pytest.raises(ValueError, match="packet"):
        module.package_extraction(tmp_path)


def test_notebook_entry_loads_yaml_through_original_service(tmp_path, monkeypatch):
    from posttrain.eval import beir_round
    from posttrain.generate import service
    from test_generation_service import Model, DummyTokenizer

    adapter = tmp_path / "inputs" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"test")
    (adapter / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": service.MODEL["model_id"], "peft_type": "LORA"}))
    (tmp_path / "configs").mkdir()
    cfg = Path(__file__).resolve().parents[1] / "configs/generation.hotpot.yaml"
    (tmp_path / "configs/generation.hotpot.yaml").write_bytes(cfg.read_bytes())
    (tmp_path / "packet.json").write_text(json.dumps({"identity": {}, "rows": []}))
    monkeypatch.setattr(beir_round, "file_digest", lambda p: CONFIG_SHA256 if p.suffix == ".json" else ADAPTER_SHA256)
    monkeypatch.setattr(service, "inspect_runtime", lambda: {"cuda_devices": [{"free_gib": 14}] * 2})
    monkeypatch.setattr(service, "generation_preflight", lambda cfg, **kw: {"ready": True, "blockers": []})
    loaded = []

    def load(cfg, *, adapter_dir):
        loaded.append(adapter_dir)
        return Model(), DummyTokenizer(), {}

    monkeypatch.setattr(service, "load_qwen35_policy", load)
    beir_round.run_job(tmp_path, adapter.parent, tmp_path / "result.json", "package")
    assert loaded == [adapter]
    assert json.loads((tmp_path / "result.json").read_bytes())["package_sha256"] == "package"

def test_length_grouping_restores_fusion_order_and_counts_partial_batches():
    script = cli("check_beir_padding.py")
    pairs = [["q", text] for text in ("xxxx", "a", "bb", "c", "yyyyy")]

    def score(batch):
        assert [p[1] for p in batch] == ["a", "c", "bb", "xxxx", "yyyyy"]
        return [1, 2, 3, 4, 5], {}

    model = SimpleNamespace(score=score, batch_size=2, max_length=512,
                            tok=lambda batch, **kw: {"input_ids": [p[1] for p in batch]})
    assert script.grouped_scores(model, pairs) == [4, 1, 3, 2, 5]
    assert script.padding_counts(model, [pairs]) == {"unpadded": 13, "original": 17, "grouped": 15}


def test_padding_benchmark_flags_changed_evidence_and_rejects_baseline_drift():
    script = cli("check_beir_padding.py")
    rows = [{"id": "q", "pool": list("ABC"), "passages": [{"title": t} for t in "ABC"]}]
    pools = [[["q", text] for text in ("aaa", "b", "cc")]]
    model = SimpleNamespace(score=lambda batch: ([3, 2, 1], {}))
    result = script.compare(model, rows, pools)
    assert result["changed_top3"] == [{"id": "q", "original": list("ABC"), "grouped": list("BCA")}]
    rows[0]["passages"].reverse()
    with pytest.raises(ValueError, match="Baseline changed"):
        script.compare(model, rows, pools)


def test_padding_sample_selection_is_reproducible():
    script = cli("check_beir_padding_sample.py")
    rows = [{"id": str(i)} for i in range(10)]
    assert script.select(rows, 5) == script.select(reversed(rows), 5)
    with pytest.raises(ValueError, match="Insufficient"):
        script.select(rows, 11)


def test_padding_sample_distinguishes_reordering_from_lost_evidence():
    script = cli("check_beir_padding_sample.py")
    pool = list("ABCD")
    scores = [3., 2., 1., 1.]
    reorder = script.compare_scores(pool, scores, [2., 3., 1., 1.], {"A", "C"})
    assert reorder["original"] == list("ABC")
    assert reorder["grouped"] == list("BAC")
    assert reorder["original_gap"] == 0
    swap = script.compare_scores(pool, scores, [3., 2., .99, 1.], {"A", "C"})
    report = script.summarize([reorder, swap])
    assert report["changed_ordered_top3"] == 2
    assert report["changed_membership"] == report["changed_support_hits"] == 1
    assert report["all_support_titles"] == [2, 1]
    with pytest.raises(ValueError, match="Invalid"):
        script.compare_scores(pool, scores, [1., 2., 3., np.nan], {"A"})


def test_padding_sample_reuses_pool_and_checks_both_sets_of_sources():
    script = cli("check_beir_padding_sample.py")
    pool = list("ABCDEFGHIJKLMNOPQRST")
    pairs = [["question", title] for title in pool]
    calls = []
    verified = []

    def score(batch):
        calls.append(batch)
        values = list(range(20, 0, -1))
        if len(calls) == 2:
            values[2], values[3] = values[3], values[2]
        return values, {}

    def rank(question, query, dense, *, initial):
        index.reranker.score(pairs)
        return [], pool, [{"title": t} for t in pool]

    index = SimpleNamespace(reranker=SimpleNamespace(score=score), rank_hybrid=rank,
                            verify_evidence=verified.extend)
    result = script.measure(index, {"id": "q", "question": "question", "supporting_facts": {"title": ["C"]}})
    assert calls == [pairs, pairs]
    assert result["support_hits"] == [1, 0]
    assert [doc["title"] for doc in verified] == list("ABCD")
    assert index.reranker.score is score


@pytest.mark.parametrize("values, retry", [
    ([5., 3., 0.1, 0., -4.], True),
    ([5., 4.95, 2., 1., -4.], True),
    ([5., 3., 3., 1., -4.], True),
    ([5., 3., 2., 0., 0.], False),
])
def test_guard_checks_only_gaps_affecting_ordered_top_three(values, retry):
    from posttrain.eval.beir import GROUPING_GAP, grouped_scores

    pairs = [["q", text] for text in ("dddd", "b", "aaa", "cc", "eeeee")]
    calls = []

    def score(batch):
        calls.append(batch)
        return (values if len(calls) == 1 else [10., 9., 8., 7., 6.]), {}

    result = grouped_scores(SimpleNamespace(score=score), pairs, fallback_gap=GROUPING_GAP)
    assert calls[0] == [pairs[i] for i in [1, 3, 2, 0, 4]]
    if retry:
        assert calls[1:] == [pairs]
        assert result == [10., 9., 8., 7., 6.]
    else:
        assert len(calls) == 1
        assert result == [values[i] for i in [3, 0, 2, 1, 4]]


@pytest.mark.parametrize("values, retry_ids", [
    ([5., 4.95, 2., 1., 0., -1., -2.], [0, 1]),
    ([5., 2., 3., 1., 0., -1., 2.05], [0, 1, 6]),
    ([5., 3., 2., 1.99, 1.98, 1., 0.], [2, 3, 4, 5]),
    ([5., 3., 2., 1., 0., 0., 0.], []),
])
def test_selective_retry_keeps_complete_original_batches(values, retry_ids):
    from posttrain.eval.beir import grouped_scores

    pairs = [["q", "x" * (7 - i)] for i in range(7)]
    calls = []

    def score(batch):
        calls.append(batch)
        if len(calls) == 1:
            return values[::-1], {}
        return [values[i] + .01 for i in retry_ids], {}

    model = SimpleNamespace(score=score, batch_size=2)
    result = grouped_scores(model, pairs, fallback_gap=.1, selective=True)
    assert calls[0] == pairs[::-1]
    assert calls[1:] == ([[pairs[i] for i in retry_ids]] if retry_ids else [])
    assert result == [v + .01 if i in retry_ids else v for i, v in enumerate(values)]


@pytest.mark.parametrize("invalid", [[1.], [np.nan, 1.]])
def test_selective_retry_rejects_invalid_scores(invalid):
    from posttrain.eval.beir import grouped_scores

    scores = iter([[5., 5., 3., 2.], invalid])
    model = SimpleNamespace(batch_size=2, score=lambda batch: (next(scores), {}))
    with pytest.raises(ValueError, match="Invalid fallback"):
        grouped_scores(model, [["q", t] for t in "abcd"], fallback_gap=.1, selective=True)


def test_padding_guard_does_not_hide_invalid_scores():
    from posttrain.eval.beir import grouped_scores

    model = SimpleNamespace(score=lambda pairs: ([1., 1., np.nan], {}))
    with pytest.raises(ValueError, match="Invalid grouped"):
        grouped_scores(model, [["q", t] for t in "abc"], fallback_gap=0.1)


@pytest.mark.parametrize("selective_first", [False, True])
def test_selective_benchmark_checks_reference_and_retry_size(selective_first):
    script = cli("check_beir_selective.py")
    pool = list("ABCDEFGHIJKLMNOPQRST")
    pairs = [["q", t * (20 - i)] for i, t in enumerate(pool)]

    def score(batch):
        if batch == pairs[::-1]:
            values = list(range(1, 21))
            values[-3] = 16.99
            return values, {}
        assert batch in (pairs, pairs[:8])
        return list(range(20, 20 - len(batch), -1)), {}

    def rank(*args, **kwargs):
        index.reranker.score(pairs)
        return [], pool, [{"title": t} for t in pool]

    verified = []
    index = SimpleNamespace(reranker=SimpleNamespace(score=score, batch_size=8), rank_hybrid=rank,
                            verify_evidence=verified.extend)
    row = {"id": "q", "question": "q"}
    ref = {"pool_sha256": digest(pool), "original": list("ABC"), "guarded": list("ABC"), "raw": list("ABD")}
    record = script.compare(index, row, ref, selective_first)
    assert record["rescored"] == 8 and record["selective"] == record["full"] == list("ABC")
    assert [doc["title"] for doc in verified] == list("ABC")
    assert script.summarize([record])["selective_changes"] == 0
    assert index.reranker.score is score
    with pytest.raises(ValueError, match="reference changed"):
        script.compare(index, row, {**ref, "pool_sha256": "wrong"}, selective_first)


@pytest.mark.parametrize("grouped_first", [False, True])
def test_padding_guard_benchmark_tracks_recovered_passage(grouped_first):
    script = cli("check_beir_padding_guard.py")
    pool = list("ABCDEFGHIJKLMNOPQRST")
    pairs = [["q", t * (20 - i)] for i, t in enumerate(pool)]

    def score(batch):
        if batch == pairs:
            return list(range(20, 0, -1)), {}
        values = list(range(1, 21))
        values[-3] = 16.99
        return values, {}

    def rank(*args, **kwargs):
        index.reranker.score(pairs)
        return [], pool, [{"title": t} for t in pool]

    verified = []
    index = SimpleNamespace(reranker=SimpleNamespace(score=score), rank_hybrid=rank,
                            verify_evidence=verified.extend)
    row = {"id": "q", "question": "q", "supporting_facts": {"title": ["C"]}}
    record = script.measure(index, row, grouped_first)
    assert record["original"] == record["guarded"] == list("ABC")
    assert record["raw"] == list("ABD")
    assert [p["title"] for p in verified] == list("ABCD")
    assert index.reranker.score is score
    report = script.summarize([record])
    assert report["fallbacks"] == report["raw_changes"] == 1
    assert report["guarded_changes"] == 0
