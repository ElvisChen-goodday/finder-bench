"""构造论述题 reranker 训练集 + 锁定测试集（按公司切分，30 家留出）。

标签来源：150 字符探针在候选页里的唯一命中（实测 93% 可定位）。
候选范围：实体命中的报告全页 ∪ 全库稠密 top-60（覆盖金标 82%）。

输出：
  test_locked.jsonl   30 家留出公司的论述题（本次切分 574 题，训练永不接触；
                      具体条数取决于实体识别结果，换语料会变，以 print 的"测试 N"为准）
  train_pairs.jsonl   {query, doc, label}  1 正 + 2 硬负 + 2 随机负
  results/label_report.json   统计（含 holdout_tickers，后续脚本共用这份切分）
"""
import collections
import json
import random
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import entity as E
import search as S

NORM = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
HOLDOUT = 30
SEED = 2026


def probes(ref, n=150, k=4):
    r = NORM(ref)
    if len(r) < 2 * n:
        return [r] if len(r) >= n else []
    step = max(1, (len(r) - n) // k)
    return [r[i:i + n] for i in range(0, len(r) - n + 1, step)][:k]


def main():
    rng = random.Random(SEED)
    rows = [r for r in pq.ParquetFile("finder.parquet").read().to_pylist()
            if (r.get("type") or "None") == "None"]
    ents = E.Entity()

    # 题量最大的 30 家留出
    cnt = collections.Counter()
    for r in rows:
        hit, _ = ents.find(r["text"])
        if len(hit) == 1:
            cnt.update(hit)
    hold = {t for t, _ in cnt.most_common(HOLDOUT)}
    print(f"留出 {len(hold)} 家：{sorted(hold)[:10]} …", flush=True)

    test, train_pool = [], []
    for r in rows:
        hit, _ = ents.find(r["text"])
        if hit & hold:
            test.append(r)
        elif not (hit & hold):
            train_pool.append(r)
    print(f"测试 {len(test)}｜训练候选 {len(train_pool)}", flush=True)

    with Path("test_locked.jsonl").open("w", encoding="utf-8") as f:
        for r in test:
            f.write(json.dumps({"qid": r["_id"], "text": r["text"], "category": r["category"],
                                "gold": r["answer"], "references": r["references"]},
                               ensure_ascii=False) + "\n")

    d = S.load()
    S.encoder()
    meta, pages, V = d["meta"], d["pages"], d["vecs"]
    npages = [NORM(p["text"]) for p in pages]
    tick = {}
    for i, m in enumerate(meta):
        tick.setdefault(m["ticker"], []).append(i)
    tick = {t: np.array(v, dtype=np.int32) for t, v in tick.items()}
    NEG = re.compile(r"exhibit\s+index|table\s+of\s+contents|^\s*signatures\s*$", re.I | re.M)
    bad = np.array([bool(NEG.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                    for p in pages])
    others = [i for i in range(len(pages))]

    report = collections.Counter()
    out = Path("train_pairs.jsonl").open("w", encoding="utf-8")
    for n, r in enumerate(train_pool, 1):
        refs = r["references"] or []
        if not refs:
            report["no_ref"] += 1
            continue
        ps = probes(refs[0] if isinstance(refs[0], str) else refs[0].get("text", ""))
        if not ps:
            report["short_ref"] += 1
            continue

        qv = S.embed([r["text"]])[0]
        sc = V.astype(np.float32) @ qv
        hit, _ = ents.find(r["text"])
        hit = [t for t in hit if t in tick]
        if hit:
            sc[np.concatenate([tick[t] for t in hit])] += 0.15
        sc[bad] -= 0.10
        top60 = np.argsort(-sc)[:60]

        cand = set(int(i) for i in top60)
        for t in hit:
            cand |= set(int(i) for i in tick[t])
        cand = sorted(cand)

        # 探针打分：每题选命中最多的唯一页
        hits = collections.Counter()
        for i in cand:
            c = sum(1 for p in ps if p in npages[i])
            if c:
                hits[i] = c
        if not hits:
            report["unlocated"] += 1
            continue
        best = max(hits.values())
        top = [i for i, c in hits.items() if c == best]
        if len(top) != 1:
            report["ambiguous"] += 1
            continue
        pos = top[0]
        label_open = True
        report["located"] += 1
        report[f"probe_hit_{best}"] += 1

        # 硬负：稠密 top-5 里没命中的；随机负：别的报告
        hard = [int(i) for i in top60[:5] if int(i) not in hits][:2]
        while len(hard) < 2:
            j = rng.choice(others)
            if j not in hits:
                hard.append(j)
        rnd = []
        while len(rnd) < 2:
            j = rng.choice(others)
            if j not in hits and j not in hard:
                rnd.append(j)

        for i, lab in [(pos, 1)] + [(i, 0) for i in hard + rnd]:
            out.write(json.dumps({"query": r["text"], "doc": pages[i]["text"][:6000],
                                  "label": lab, "qid": r["_id"],
                                  "doc_id": meta[i]["doc_id"]}, ensure_ascii=False) + "\n")

        if n % 300 == 0:
            print(f"  {n}/{len(train_pool)}｜已标 {report['located']}", flush=True)
    out.close()

    report["holdout_tickers"] = sorted(hold)
    report["test_n"] = len(test)
    json.dump(dict(report), open("results/label_report.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "holdout_tickers"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(
        description="Build narrative reranker pairs + the locked test split "
                    "(writes test_locked.jsonl, train_pairs.jsonl, results/label_report.json). "
                    "No arguments: it just runs.").parse_args()
    main()
