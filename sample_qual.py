"""抽论述题：type=None（论文的 Qualitative 4,820 题），按 category 分层，固定 seed。

输出 sampled_qual.jsonl：{qid, text, category, gold, references}
"""
import json
import random
import sys
from collections import defaultdict

import pyarrow.parquet as pq

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
SEED = 2026

rows = [r for r in pq.ParquetFile("finder.parquet").read().to_pylist()
        if (r.get("type") or "None") == "None"]
print(f"论述题池 {len(rows)}（全库 5,703）")

by = defaultdict(list)
for r in rows:
    by[r["category"]].append(r)

rng = random.Random(SEED)
per = N // len(by)
picked, rest = [], []
for cat, lst in sorted(by.items()):
    idx = list(range(len(lst)))
    rng.shuffle(idx)
    picked += [lst[i] for i in idx[:per]]
    rest += [lst[i] for i in idx[per:]]
if len(picked) < N:
    rng.shuffle(rest)
    picked += rest[:N - len(picked)]
picked = picked[:N]

with open("sampled_qual.jsonl", "w", encoding="utf-8") as f:
    for i, r in enumerate(picked):
        f.write(json.dumps({"qid": r["_id"], "text": r["text"], "category": r["category"],
                            "gold": r["answer"], "references": r["references"]},
                           ensure_ascii=False) + "\n")

from collections import Counter
print(f"抽出 {len(picked)} 题｜seed={SEED}")
print("类别分布:", dict(Counter(p["category"] for p in picked)))
print("样例:", picked[0]["text"][:70])
