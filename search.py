"""页级检索：query → top-k 页（BGE-M3 单向量，一页一个向量）。

用法：
  python search.py "Delta in CBOE Data & Access Solutions rev from 2021-23" [k] [ticker]
  python search.py --eval 100        # 抽 100 题做内容命中率体检（不需要 id 对齐）
"""
import json
import re
import sys

import numpy as np

BGE = "BAAI/bge-m3"
_M = {}


def load():
    if "vecs" in _M:
        return _M
    _M["vecs"] = np.load("vectors.npy")
    _M["meta"] = [json.loads(l) for l in open("meta.jsonl", encoding="utf-8")]
    _M["pages"] = [json.loads(l) for l in open("pages.jsonl", encoding="utf-8")]
    return _M


def encoder():
    if "enc" in _M:
        return _M["enc"]
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BGE)
    mdl = AutoModel.from_pretrained(BGE, dtype=torch.bfloat16, device_map="cuda").eval()
    _M["enc"] = (tok, mdl, torch)
    return _M["enc"]


def embed(texts, maxlen=512):
    tok, mdl, torch = encoder()
    with torch.no_grad():
        enc = tok(texts, padding=True, truncation=True, max_length=maxlen,
                  return_tensors="pt").to("cuda")
        v = mdl(**enc).last_hidden_state[:, 0].float()
        v = torch.nn.functional.normalize(v, dim=-1)
    return v.cpu().numpy().astype(np.float32)


def search(q, k=5, ticker=None):
    d = load()
    qv = embed([q])[0]
    if ticker:
        idx = [i for i, m in enumerate(d["meta"]) if m["ticker"] == ticker]
        sub = d["vecs"][idx]
        sc = sub.astype(np.float32) @ qv
        top = np.argsort(-sc)[:k]
        return [(d["meta"][idx[i]], float(sc[i])) for i in top]
    sc = d["vecs"].astype(np.float32) @ qv
    top = np.argsort(-sc)[:k]
    return [(d["meta"][i], float(sc[i])) for i in top]


NUM = re.compile(r"-?\d[\d,]*\.?\d+")


def content_hit(page_text, refs, thresh=0.6):
    """朴素体检：该页是否覆盖参考里 ≥thresh 的数字（不做 id 对齐）。"""
    want = set()
    for r in refs:
        want |= set(NUM.findall(r if isinstance(r, str) else r.get("text", "")))
    if not want:
        return None
    got = set(NUM.findall(page_text))
    return len(want & got) / len(want) >= thresh


def eval_probe(n=100):
    rows = json.loads(json.dumps(__import__("json").loads(
        __import__("json").dumps([], ensure_ascii=False))))
    import pyarrow.parquet as pq
    t = pq.ParquetFile("finder.parquet").read().to_pylist()[:n]
    d = load()
    hits = {1: 0, 3: 0, 5: 0}
    tot = 0
    for r in t:
        q = r["text"]
        out = search(q, k=5)
        ok = None
        for rank, (m, _) in enumerate(out, 1):
            if content_hit(d["pages"][m["i"]]["text"], r["references"]):
                ok = rank
                break
        if ok is None:
            # 也看前 5 里是否有任一页部分覆盖
            ok = 99
        for k in hits:
            if ok <= k:
                hits[k] += 1
        tot += 1
    print(f"内容命中（参考数字覆盖 ≥60%，非 id 对齐）：n={tot}")
    for k in (1, 3, 5):
        print(f"  hit@{k}: {100*hits[k]/tot:.1f}%")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--eval":
        eval_probe(int(sys.argv[2]) if len(sys.argv) > 2 else 100)
        return
    q = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    tk = sys.argv[3] if len(sys.argv) > 3 else None
    d = load()
    print(f"库：{len(d['meta']):,} 页｜query: {q}\n")
    for rank, (m, s) in enumerate(search(q, k, tk), 1):
        p = d["pages"][m["i"]]
        head = p["text"][:220].replace("\n", " ")
        print(f"[{rank}] cos={s:.3f}｜{m['doc_id']}｜{m['nchars']}字符 表{m['n_tables']}")
        print(f"    {head}\n")


if __name__ == "__main__":
    main()
