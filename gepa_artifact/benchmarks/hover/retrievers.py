"""Opt-in retrievers for the retriever extension (Retriever_Extension_Plan.md).

hover_program.search stays the BM25 search of the artifact unless GEPA_RETRIEVER is set. With
GEPA_RETRIEVER=e5, hover_program replaces it by the dense search made here, which returns the
same "Title | text" strings of the same corpus, so the metrics and feedback functions of HoVer
and HotpotQA work unchanged.

This module imports nothing from the package, so the index builder can load it from its file
without importing dspy or the benchmarks. faiss, torch and sentence-transformers are imported
only when a dense search is first made or called.

Environment (read when hover_program is imported):
  GEPA_RETRIEVER         bm25 (default) or e5
  GEPA_DENSE_INDEX_DIR   folder with manifest.json and the FAISS index (required for e5)
  GEPA_DENSE_NPROBE      IVF lists searched per query (default: the manifest's value)
  GEPA_DENSE_DEVICE      device of the query encoder, cpu (default) or cuda
  GEPA_DENSE_THREADS     torch and faiss threads per process (default 1; the evaluation
                         already runs one search per worker thread)
  GEPA_SEARCH_LOG        file that gets one JSON line per search() call
"""
import hashlib
import json
import os
import threading
import time

import ujson

CORPUS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wiki.abstracts.2017.jsonl")
DENSE_RETRIEVERS = ("e5",)


def passage_text(line: dict) -> str:
    """The passage string, exactly as hover_program.init_retriever builds it for BM25."""
    return f"{line['title']} | {' '.join(line['text'])}"


def load_corpus(path: str = CORPUS_FILE, limit: int | None = None) -> list[str]:
    """All passages in file order (the first `limit` only, for smoke tests)."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} is missing. It is extracted on the first BM25 search; run one BM25 search "
            "(GEPA_RETRIEVER unset) once, or extract wiki.abstracts.2017.tar.gz into that folder."
        )
    corpus = []
    with open(path) as f:
        for line in f:
            if limit is not None and len(corpus) >= limit:
                break
            corpus.append(passage_text(ujson.loads(line)))
    return corpus


def corpus_sha256(corpus: list[str]) -> str:
    """Hash of the passage list in order; the index's rows are tied to it (check C4)."""
    h = hashlib.sha256()
    for p in corpus:
        h.update(p.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def read_manifest(index_dir: str) -> dict:
    path = os.path.join(index_dir, "manifest.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: GEPA_DENSE_INDEX_DIR must point at a finished index (stage 1).")
    with open(path) as f:
        return json.load(f)


class DenseIndex:
    """Corpus, FAISS index and query encoder of one process, loaded once on first use."""

    def __init__(self, index_dir: str, manifest: dict, nprobe: int, device: str, threads: int):
        self.index_dir, self.manifest, self.nprobe = index_dir, manifest, nprobe
        self.device, self.threads = device, threads
        self.lock = threading.Lock()
        self.loaded = False

    def load(self):
        if self.loaded:
            return
        with self.lock:
            if self.loaded:
                return
            import faiss
            import torch
            from sentence_transformers import SentenceTransformer

            m = self.manifest
            corpus = load_corpus(limit=m.get("smoke"))
            if len(corpus) != m["n_passages"] or corpus_sha256(corpus) != m["corpus_sha256"]:
                raise RuntimeError("The corpus does not match the index manifest (check C4): rebuild the index for this corpus.")
            torch.set_num_threads(self.threads)
            faiss.omp_set_num_threads(self.threads)
            index = faiss.read_index(os.path.join(self.index_dir, m["index_file"]))
            if index.ntotal != m["n_passages"]:
                raise RuntimeError(f"index has {index.ntotal} vectors, manifest says {m['n_passages']}")
            index.nprobe = self.nprobe
            model = SentenceTransformer(m["model"], revision=m["revision"], device=self.device)
            model.max_seq_length = m["max_seq_length"]
            # One encode under the lock: the fast tokenizer sets its truncation and padding on its first call,
            # and threads doing that at the same time can fail with "Already borrowed" (GEPA's val passes run
            # 64 threads). Later calls use the same settings and change nothing.
            model.encode([m["query_prefix"] + "warm-up"], normalize_embeddings=m["normalize"], show_progress_bar=False)
            self.corpus, self.index, self.model = corpus, index, model
            self.loaded = True

    def search_ids(self, query: str, k: int) -> list[int]:
        self.load()
        q = self.model.encode(
            [self.manifest["query_prefix"] + query],
            normalize_embeddings=self.manifest["normalize"],
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        _, ids = self.index.search(q, k)
        return [int(i) for i in ids[0] if i >= 0]


def make_dense_search(retriever: str, cache, dotdict):
    """A search(query, k) with the BM25 search's interface, memoized under its own name."""
    if retriever not in DENSE_RETRIEVERS:
        raise ValueError(f"GEPA_RETRIEVER={retriever!r} is not known; use bm25 or one of {DENSE_RETRIEVERS}")
    index_dir = os.environ.get("GEPA_DENSE_INDEX_DIR", "").strip()
    if not index_dir:
        raise ValueError(f"GEPA_RETRIEVER={retriever} needs GEPA_DENSE_INDEX_DIR (the folder of the stage 1 index).")
    manifest = read_manifest(index_dir)
    if manifest["retriever"] != retriever:
        raise ValueError(f"the index in {index_dir} is for {manifest['retriever']!r}, not {retriever!r}")
    if manifest.get("smoke") and os.environ.get("GEPA_DENSE_ALLOW_SMOKE") != "1":
        raise ValueError(f"{index_dir} is a smoke-test index over the first {manifest['smoke']} passages only; "
                         "it is refused unless GEPA_DENSE_ALLOW_SMOKE=1 (tests only)")
    nprobe = int(os.environ.get("GEPA_DENSE_NPROBE") or manifest["nprobe"])
    dense = DenseIndex(
        index_dir, manifest, nprobe,
        device=os.environ.get("GEPA_DENSE_DEVICE", "cpu"),
        threads=int(os.environ.get("GEPA_DENSE_THREADS", "1")),
    )
    # The memoize name holds everything that changes the results, so a retriever cache folder can
    # never answer with another retriever's (or another index's) passages (check C3).
    cache_name = f"search[{retriever}|{manifest['model']}@{manifest['revision'][:8]}|{manifest['index_sha256'][:12]}|nprobe={nprobe}]"

    @cache.memoize(name=cache_name)
    def search(query: str, k: int):
        ids = dense.search_ids(query, k)
        run = {dense.corpus[i]: None for i in ids}  # drops duplicate passages in rank order, like the BM25 search
        return dotdict({"passages": list(run.keys())[:k]})

    search.dense = dense
    search.cache_name = cache_name
    return search


_tag = threading.local()


def set_search_tag(tag):
    """Labels the search-log lines written by this thread (e.g. the test example being run)."""
    _tag.value = tag


def with_search_log(search_fn, retriever: str, path: str):
    """Wraps search() so every call, cache hits included, appends one JSON line to path."""
    lock = threading.Lock()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def search(query: str, k: int):
        out = search_fn(query, k)
        rec = {
            "retriever": retriever,
            "tag": getattr(_tag, "value", None),
            "query": query,
            "k": k,
            "titles": [p.split(" | ")[0] for p in out.passages],
            "time": round(time.time(), 3),
        }
        line = json.dumps(rec, ensure_ascii=False)
        with lock, open(path, "a") as f:
            f.write(line + "\n")
        return out

    search.__wrapped__ = search_fn
    return search
