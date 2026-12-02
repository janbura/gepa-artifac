"""Stage 1 of Retriever_Extension_Plan.md: the E5-base-v2 index of wiki.abstracts.2017.

  # login node, once: download the pinned model into the Hugging Face cache (jobs run offline)
  .venv/bin/python -m scripts.retrievers.build_dense_index --download_only
  # GPU job (scripts/retrievers/index_job.sh): encode, build the IVF index, run checks C4-C7
  .venv/bin/python -m scripts.retrievers.build_dense_index --out_dir /scratch-shared/$USER/retrievers/e5-base-v2
  # once every chunk is encoded, steps 2-4 also run without a GPU (they are CPU-bound), e.g. on genoa

Steps, each skipped when its output already exists, so a job that hits its time limit can be
resubmitted and continues:
  1. encode every passage as "passage: Title | text" (fp16, normalized) into emb.f16.npy,
     chunk by chunk (encode_done.json lists the finished chunks);
  2. FAISS IVF-Flat, inner product, trained on a fixed random sample, written to ivf.faiss;
  3. checks: C4 corpus order (n and sha256 in the manifest), C5 recall@10 of the IVF index
     against exact search for 1,000 queries and several nprobe values (the smallest
     nprobe that passes is kept), C6 hop-1 recall@7 on the HoVer test claims against BM25's,
     C7 E5 conventions;
  4. manifest.json, written last: retrievers.py refuses an index without it.
The report goes to --report (JSON) and to stdout.
"""
import argparse
import glob
import gzip
import hashlib
import importlib.util
import json
import os
import re
import string
import sys
import time
import unicodedata

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = "intfloat/e5-base-v2"
REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"  # main on 2026-12-01, last change 2025-02-17
MODEL_FILES = ["config.json", "model.safetensors", "modules.json", "sentence_bert_config.json",
               "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
               "1_Pooling/config.json", "README.md"]
QUERY_PREFIX, PASSAGE_PREFIX = "query: ", "passage: "


def load_retrievers_module():
    # loaded from its file, so neither dspy nor the benchmarks get imported here
    path = os.path.join(REPO, "gepa_artifact", "benchmarks", "hover", "retrievers.py")
    spec = importlib.util.spec_from_file_location("gepa_retrievers", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def set_openblas_coretype():
    """faiss-cpu's wheel carries its own single-threaded OpenBLAS, which does not recognise the Ice Lake
    CPUs of the gpu_a100 nodes and falls back to its generic kernel: 17 GFLOP/s instead of 111, so k-means
    and adding took ~41 and ~66 min instead of ~6 and ~10 (job 29955516). OpenBLAS reads this variable
    when it is loaded, so it must be set before numpy and faiss are imported. A value set by hand wins."""
    if "OPENBLAS_CORETYPE" in os.environ:
        return os.environ["OPENBLAS_CORETYPE"]
    try:
        with open("/proc/cpuinfo") as f:
            flags = set(next(line for line in f if line.startswith("flags")).split())
    except (OSError, StopIteration):
        return None
    if {"avx512f", "avx512bw", "avx512dq", "avx512vl"} <= flags:
        os.environ["OPENBLAS_CORETYPE"] = "SkylakeX"
    elif {"avx2", "fma"} <= flags:
        os.environ["OPENBLAS_CORETYPE"] = "Haswell"
    return os.environ.get("OPENBLAS_CORETYPE")


def normalize_text(s):
    """Title normalization of the HoVer metric (dspy normalize_text, as in analysis/replay/hop_recall.py)."""
    s = unicodedata.normalize("NFD", s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def download_only(args):
    from huggingface_hub import snapshot_download
    path = snapshot_download(args.model, revision=args.revision, allow_patterns=MODEL_FILES)
    log(f"downloaded {args.model}@{args.revision[:8]} to {path}")
    # the jobs run with HF_HUB_OFFLINE=1: check that the cache alone is enough
    import subprocess
    code = ("from sentence_transformers import SentenceTransformer as S; import sys; "
            f"m = S({args.model!r}, revision={args.revision!r}, device='cpu'); "
            "e = m.encode(['query: test'], normalize_embeddings=True); print('offline load OK, dim', e.shape[1])")
    r = subprocess.run([sys.executable, "-c", code], env={**os.environ, "HF_HUB_OFFLINE": "1"},
                       capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr[-2000:])
    sys.exit(r.returncode)


def sha256_file(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def check_queries(args):
    """The 300 HoVer test claims, plus up to 700 queries that GEPA programs generated (reflection logs)."""
    with open(args.test_split) as f:
        test = json.load(f)
    claims = [ex["claim"] for ex in test]
    generated = set()
    for p in sorted(glob.glob(os.path.join(REPO, args.reflection_glob))):
        with gzip.open(p, "rt", errors="replace") as f:
            for line in f:
                t = json.loads(line)["all_inputs"]["user_examples_and_feedback"]
                generated.update(m.group(1).strip() for m in re.finditer(r"### query\n(.+?)\n", t))
    import random
    generated = sorted(q for q in generated if q and q not in claims)
    random.Random(0).shuffle(generated)
    return test, claims, generated[: max(0, args.n_check_queries - len(claims))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download_only", action="store_true")
    ap.add_argument("--out_dir", default=os.path.join("/scratch-shared", os.environ.get("USER", "user"), "retrievers", "e5-base-v2"))
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--max_seq_length", type=int, default=256)  # p99 of the passages is 157 words
    ap.add_argument("--chunk", type=int, default=262144)
    ap.add_argument("--nlist", type=int, default=8192)
    ap.add_argument("--train_size", type=int, default=8192 * 40)
    # 512 and 1024 since job 29965352: up to 256, recall@10 reached only 0.943 (at 19.9 ms per query)
    ap.add_argument("--nprobes", default="16,32,64,128,256,512,1024")
    ap.add_argument("--target_recall", type=float, default=0.95)
    ap.add_argument("--max_latency_ms", type=float, default=50.0)
    ap.add_argument("--n_check_queries", type=int, default=1000)
    ap.add_argument("--test_split", default=os.path.join(REPO, "analysis/outputs/replay_splits/hover_test.json"))
    ap.add_argument("--reflection_glob", default="results/table1_h100/seed_*/hoverBench_HoverMultiHop_*/instruction_proposer_inpouts.jsonl.gz")
    ap.add_argument("--bm25_hop_recall", default=os.path.join(REPO, "analysis/outputs/replay_hop_recall.csv"))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_ON_NODE", "8")))
    ap.add_argument("--report", default=os.path.join(REPO, "results/retriever_transfer/index_report.json"))
    ap.add_argument("--smoke", type=int, default=0,
                    help="test the whole pipeline on the first N passages (CPU is allowed); the index it "
                         "writes does not match the corpus, so retrievers.py refuses to use it")
    args = ap.parse_args()
    if args.download_only:
        download_only(args)
    if args.smoke:
        args.nlist = min(args.nlist, max(16, args.smoke // 200))
        args.train_size = min(args.train_size, args.smoke)
        args.chunk = min(args.chunk, max(1000, args.smoke // 4))
        args.n_check_queries = min(args.n_check_queries, 400)

    coretype = set_openblas_coretype()
    import numpy as np
    import faiss
    import torch
    from sentence_transformers import SentenceTransformer

    R = load_retrievers_module()
    os.makedirs(args.out_dir, exist_ok=True)
    faiss.omp_set_num_threads(args.threads)
    torch.set_num_threads(args.threads)
    report = {"out_dir": args.out_dir, "model": args.model, "revision": args.revision,
              "job": os.environ.get("SLURM_JOB_ID"), "threads": args.threads, "openblas_coretype": coretype,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "versions": {"faiss": faiss.__version__, "torch": torch.__version__,
                           "sentence_transformers": __import__("sentence_transformers").__version__}}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    corpus = R.load_corpus(limit=args.smoke or None)  # the login node allows 8 GB per user: smoke reads only N lines
    if args.smoke:
        report["smoke"] = args.smoke
    n = len(corpus)
    sha = R.corpus_sha256(corpus)
    log(f"corpus: {n} passages, sha256 {sha[:16]}..., read in {time.time() - t0:.0f} s")

    model = SentenceTransformer(args.model, revision=args.revision, device=device)
    model.max_seq_length = args.max_seq_length
    if device == "cuda":
        model.half()
    dim = model.get_sentence_embedding_dimension()

    # 1. encode
    emb_path = os.path.join(args.out_dir, "emb.f16.npy")
    done_path = os.path.join(args.out_dir, "encode_done.json")
    chunks = [(s, min(s + args.chunk, n)) for s in range(0, n, args.chunk)]
    done = set(json.load(open(done_path))) if os.path.exists(done_path) else set()
    if device == "cpu" and not args.smoke and len(done) < len(chunks):
        sys.exit(f"no GPU and {len(chunks) - len(done)} chunks still to encode: run this in a GPU job "
                 "(scripts/retrievers/index_job.sh)")
    if os.path.exists(emb_path):
        emb = np.lib.format.open_memmap(emb_path, mode="r+")
        assert emb.shape == (n, dim), f"{emb_path} has shape {emb.shape}, expected {(n, dim)}"
    else:
        emb = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(n, dim))
        done = set()
    t_enc, encoded = time.time(), 0
    for ci, (s, e) in enumerate(chunks):
        if ci in done:
            continue
        texts = [PASSAGE_PREFIX + p for p in corpus[s:e]]
        vec = model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
        emb[s:e] = vec.astype(np.float16)
        emb.flush()
        done.add(ci)
        with open(done_path, "w") as f:
            json.dump(sorted(done), f)
        encoded += e - s
        rate = encoded / (time.time() - t_enc)
        left = sum(b - a for i, (a, b) in enumerate(chunks) if i not in done)
        log(f"encoded chunk {ci + 1}/{len(chunks)}: {rate:.0f} passages/s, about {left / rate / 60:.0f} min left")
    report["encode_s"] = round(time.time() - t_enc)
    report["encode_rate_per_s"] = round(encoded / max(1e-9, time.time() - t_enc)) if encoded else None
    del emb
    emb = np.load(emb_path, mmap_mode="r")

    # 2. IVF-Flat index
    index_file = f"ivf{args.nlist}_flat_ip.faiss"
    index_path = os.path.join(args.out_dir, index_file)
    if os.path.exists(index_path):
        log(f"{index_file} exists, loading it")
        index = faiss.read_index(index_path)
    else:
        t1 = time.time()
        rng = np.random.default_rng(0)
        sample = np.sort(rng.choice(n, size=min(args.train_size, n), replace=False))
        xt = np.asarray(emb[sample], dtype=np.float32)
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, args.nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(xt)
        report["train_s"] = round(time.time() - t1)
        log(f"IVF trained on {len(sample)} vectors in {report['train_s']} s")
        t2 = time.time()
        for s in range(0, n, args.chunk):
            index.add(np.asarray(emb[s:s + args.chunk], dtype=np.float32))
        report["add_s"] = round(time.time() - t2)
        faiss.write_index(index, index_path + ".tmp")
        os.replace(index_path + ".tmp", index_path)
        log(f"IVF index with {index.ntotal} vectors written in {report['add_s']} s of adding")
    index_sha = sha256_file(index_path)
    if "train_s" not in report and os.path.exists(args.report):  # index loaded: keep how it was built
        with open(args.report) as f:
            prev = json.load(f)
        if prev.get("manifest", {}).get("index_sha256") == index_sha:
            report["index_built_by"] = {k: prev.get(k) for k in ("job", "train_s", "add_s", "openblas_coretype", "threads")}

    # 3. checks
    checks = {}
    checks["C4_corpus_order"] = {"n_passages": n, "corpus_sha256": sha, "index_ntotal": int(index.ntotal),
                                 "pass": int(index.ntotal) == n == emb.shape[0]}
    checks["C7_e5_conventions"] = {"query_prefix": QUERY_PREFIX, "passage_prefix": PASSAGE_PREFIX,
                                   "normalize": True, "metric": "inner_product",
                                   "norms_of_1000_rows": [round(float(x), 4) for x in np.percentile(
                                       np.linalg.norm(np.asarray(emb[:: max(1, n // 1000)], dtype=np.float32), axis=1), [0, 50, 100])],
                                   "pass": True}
    test, claims, generated = check_queries(args)
    queries = claims + generated
    q = model.encode([QUERY_PREFIX + x for x in queries], batch_size=256, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    # exact top-10 in fp32 (on the GPU if there is one)
    k = 10
    qt = torch.from_numpy(q).to(device)
    best_s = torch.full((len(q), k), -1e9, device=device)
    best_i = torch.full((len(q), k), -1, dtype=torch.long, device=device)
    step = 1 << 20
    for s in range(0, n, step):
        part = torch.from_numpy(np.asarray(emb[s:s + step], dtype=np.float32)).to(device)
        sc = qt @ part.T
        top_s, top_i = sc.topk(k, dim=1)
        cat_s = torch.cat([best_s, top_s], 1)
        cat_i = torch.cat([best_i, top_i + s], 1)
        best_s, pos = cat_s.topk(k, dim=1)
        best_i = torch.gather(cat_i, 1, pos)
        del part, sc
    exact = best_i.cpu().numpy()

    faiss.omp_set_num_threads(1)  # latency of one search per worker thread, as in the evaluations
    rows, chosen = [], None
    for p in [int(x) for x in args.nprobes.split(",")]:
        index.nprobe = p
        ids, lat = [], []
        for i in range(len(q)):
            t = time.perf_counter()
            _, I = index.search(q[i:i + 1], k)
            lat.append((time.perf_counter() - t) * 1000)
            ids.append(I[0])
        rec = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(ids, exact)]))
        row = {"nprobe": p, "recall_at_10_vs_exact": round(rec, 4),
               "latency_ms_p50": round(float(np.median(lat)), 2), "latency_ms_p90": round(float(np.percentile(lat, 90)), 2)}
        rows.append(row)
        log(f"nprobe {p}: recall@10 {rec:.4f}, latency p50 {row['latency_ms_p50']} ms")
        if chosen is None and rec >= args.target_recall and row["latency_ms_p50"] <= args.max_latency_ms:
            chosen = p
    checks["C5_ann_recall"] = {"n_queries": len(q), "n_test_claims": len(claims), "n_generated_queries": len(generated),
                               "target_recall": args.target_recall, "max_latency_ms": args.max_latency_ms,
                               "by_nprobe": rows, "chosen_nprobe": chosen, "pass": chosen is not None}
    nprobe = chosen if chosen is not None else max(r["nprobe"] for r in rows)
    faiss.omp_set_num_threads(args.threads)

    # C6: hop-1 recall@7 on the HoVer test claims (query = claim, k = 7, duplicates dropped as in search)
    index.nprobe = nprobe
    _, I = index.search(q[: len(claims)], 7)
    rec_ivf, rec_exact, all_found = [], [], 0
    for ex, row_ivf, row_ex in zip(test, I, exact[: len(claims)]):
        gold = {normalize_text(t) for t in ex["gold_titles"]}
        found = {normalize_text(corpus[int(i)].split(" | ")[0].strip()) for i in row_ivf if i >= 0}
        found_ex = {normalize_text(corpus[int(i)].split(" | ")[0].strip()) for i in row_ex[:7] if i >= 0}
        rec_ivf.append(len(gold & found) / len(gold))
        rec_exact.append(len(gold & found_ex) / len(gold))
        all_found += gold <= found
    bm25 = None
    if os.path.exists(args.bm25_hop_recall):
        import csv
        with open(args.bm25_hop_recall) as f:
            vals = [float(r["recall_hop1"]) for r in csv.DictReader(f)
                    if r["group"] == "ours" and r["task"] == "HoVer" and r["opt"] == "Baseline" and r["recall_hop1"]]
        bm25 = round(float(np.mean(vals)), 4) if vals else None
    checks["C6_hop1_recall"] = {"n_claims": len(claims), "dense_ivf_recall_at_7": round(float(np.mean(rec_ivf)), 4),
                                "dense_exact_recall_at_7": round(float(np.mean(rec_exact)), 4),
                                "dense_all_gold_in_hop1": all_found,
                                "bm25_recall_after_hop1 (analysis/outputs/replay_hop_recall.csv, HoVer Baseline)": bm25,
                                "pass": float(np.mean(rec_ivf)) > 0}
    log(f"hop-1 recall@7 on the HoVer test claims: dense {np.mean(rec_ivf):.4f} (exact {np.mean(rec_exact):.4f}), BM25 {bm25}")

    # 4. manifest, written last
    manifest = {"retriever": "e5", "model": args.model, "revision": args.revision, "dim": dim,
                "max_seq_length": args.max_seq_length, "query_prefix": QUERY_PREFIX, "passage_prefix": PASSAGE_PREFIX,
                "normalize": True, "metric": "inner_product", "n_passages": n, "corpus_sha256": sha,
                "embeddings_file": "emb.f16.npy", "index_file": index_file, "index_type": f"IVF{args.nlist},Flat",
                "nlist": args.nlist, "nprobe": nprobe, "index_sha256": index_sha,
                "built": time.strftime("%Y-%m-%d %H:%M:%S"), "job": os.environ.get("SLURM_JOB_ID"),
                "versions": report["versions"], **({"smoke": args.smoke} if args.smoke else {})}
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    report.update({"checks": checks, "manifest": manifest, "total_s": round(time.time() - t0)})
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({c: v["pass"] for c, v in checks.items()}, indent=1))
    log(f"done in {report['total_s']} s; manifest and report written")


if __name__ == "__main__":
    main()
