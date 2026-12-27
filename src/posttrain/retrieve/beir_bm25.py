"""Build bm25s postings from the full corpus without retaining Python token lists."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix

from posttrain.retrieve.bm25 import bm25s, tokenize
from posttrain.retrieve.snapshot import digest, file_digest, write_json


def _build(corpus, count, work, target):
    vocab = {}
    lengths = np.empty(count, dtype=np.int32)
    offsets = np.zeros(count + 1, dtype=np.int32)
    term_ids, frequencies = [], []
    n = 0
    with (work / "ids").open("wb") as ids, (work / "tf").open("wb") as tf, \
            (target / "titles.jsonl").open("wb") as titles, corpus.open("rb") as source:
        for n, line in enumerate(source, 1):
            row = json.loads(line)
            titles.write((json.dumps(row["title"], ensure_ascii=False) + "\n").encode("utf8"))
            tokens = tokenize(f"{row['title']} {row['text']}")
            lengths[n - 1] = len(tokens)
            counts = Counter(tokens)
            for token in counts:
                term_ids.append(vocab.setdefault(token, len(vocab)))
            frequencies.extend(counts.values())
            offsets[n] = int(offsets[n - 1]) + len(counts)
            if n % 32768 == 0 or n == count:
                np.asarray(term_ids, dtype=np.int32).tofile(ids)
                np.asarray(frequencies, dtype=np.float32).tofile(tf)
                term_ids.clear()
                frequencies.clear()
                print(f"Tokenized {n} / {count}", flush=True)
    if n != count or not vocab:
        raise ValueError("Unexpected BM25 corpus size or empty vocabulary")

    # Transposing the sparse layout once gives global document frequencies
    # while the input term counts stay file-backed.
    csr = csr_matrix((np.memmap(work / "tf", dtype=np.float32, mode="r"),
                      np.memmap(work / "ids", dtype=np.int32, mode="r"), offsets),
                     shape=(count, len(vocab)))
    csc = csr.tocsc()
    del csr
    model = bm25s.BM25(method="lucene", k1=1.5, b=0.75)
    mean_length = lengths.mean()
    df = np.diff(csc.indptr)
    idf = np.log(1 + (count - df + 0.5) / (df + 0.5)).astype(np.float32)
    for start in range(0, len(df), 16384):
        end = min(start + 16384, len(df))
        span = slice(csc.indptr[start], csc.indptr[end])
        tf = csc.data[span]
        doc_lengths = lengths[csc.indices[span]]
        # Match bm25s 0.3.17: float32 IDF, float64 length correction, float32 postings.
        score = tf / (model.k1 * (1 - model.b + model.b * doc_lengths / mean_length) + tf)
        tf[:] = np.repeat(idf[start:end], df[start:end]) * score
        if not np.isfinite(tf).all():
            raise ValueError("Nonfinite BM25 posting")
    model.scores = {"data": csc.data, "indices": csc.indices, "indptr": csc.indptr, "num_docs": count}
    model.vocab_dict = vocab
    model.nonoccurrence_array = None
    model.save(target, show_progress=False)
    return {"terms": len(vocab), "postings": int(csc.nnz), "mean_length": float(mean_length)}


def verify_bm25(directory, meta):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    identity = {k: v for k, v in manifest.items() if k != "fingerprint"}
    if (digest(identity) != manifest["fingerprint"] or manifest["source"] != meta["fingerprint"]
            or manifest["count"] != meta["n_documents"] or manifest["bm25s"] != bm25s.__version__):
        raise ValueError("Incompatible BM25 index")
    for name, expected in manifest["files"].items():
        if file_digest(directory / name) != expected:
            raise ValueError(f"BM25 checksum mismatch: {name}")
    return manifest


def build_bm25(corpus: Path, meta, directory: Path):
    if file_digest(corpus) != meta["corpus_sha256"]:
        raise ValueError("BM25 input checksum mismatch")
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent) as temp:
            work = Path(temp)
            target = work / "bm25"
            target.mkdir()
            stats = _build(corpus, meta["n_documents"], work, target)
            manifest = {"schema_version": 1, "source": meta["fingerprint"], "count": meta["n_documents"],
                        "bm25s": bm25s.__version__, "method": "lucene", "k1": 1.5, "b": 0.75, **stats,
                        "files": {p.name: file_digest(p) for p in sorted(target.iterdir())}}
            write_json(target / "manifest.json", {**manifest, "fingerprint": digest(manifest)})
            target.rename(directory)
    return verify_bm25(directory, meta)


class DiskBM25:
    def __init__(self, directory, meta):
        self.manifest = verify_bm25(directory, meta)
        self.model = bm25s.BM25.load(str(directory), mmap=True, load_corpus=False, allow_pickle=False)
        with (directory / "titles.jsonl").open("rb") as f:
            self.titles = [json.loads(line) for line in f]
        if len(self.titles) != self.manifest["count"] or len(self.titles) != self.model.scores["num_docs"]:
            raise ValueError("BM25 titles or score matrix have the wrong size")

    def search(self, query, k):
        hits = self.model.retrieve([tokenize(query)], k=min(k, len(self.titles)),
                                   show_progress=False, backend_selection="numpy")
        return [(self.titles[i], float(s)) for i, s in zip(hits.documents[0], hits.scores[0])]
