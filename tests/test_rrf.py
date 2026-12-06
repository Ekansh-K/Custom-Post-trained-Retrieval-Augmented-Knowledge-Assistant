from posttrain.retrieve.bm25 import Bm25Index
from posttrain.retrieve.hybrid import rrf_fuse


def test_rrf_promotes_docs_in_both_lists():
    bm25 = [("a", 10.0), ("b", 9.0), ("c", 1.0)]
    dense = [("c", 0.9), ("a", 0.5), ("d", 0.1)]
    fused = rrf_fuse([bm25, dense], k=3, rrf_k=60)
    ids = [d for d, _ in fused]
    assert ids[0] == "a"
    assert "c" in ids


def test_bm25_search_ranks_matching_doc():
    corpus = [
        {"doc_id": "cats", "title": "Cats", "text": "Cats chase mice."},
        {"doc_id": "dogs", "title": "Dogs", "text": "Dogs chase balls."},
        {"doc_id": "birds", "title": "Birds", "text": "Birds build nests."},
    ]
    index = Bm25Index(corpus)
    hits = index.search("mice chase", k=2)
    assert hits
    assert hits[0][0] == "cats"
