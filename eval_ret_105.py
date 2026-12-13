"""105 道数值题：检索层 R@k 对比（论述路 vs 数值路）。

金标页口径与 pilot_a15 / eval_rerank 一致：references 中的数字覆盖率最高的页，
且覆盖率 ≥0.6 且唯一，才算有金标页。
"""
import json
import pickle
import re

NUMR = re.compile(r"-?[\d,]*\.?\d+")


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


meta = [json.loads(l) for l in open("meta.jsonl", encoding="utf-8")]
did2idx = {m["doc_id"]: i for i, m in enumerate(meta)}
pnums = [set(x.replace(",", "") for x in s)
         for s in pickle.loads(open("page_nums.pkl", "rb").read())]

items = load("test_num.jsonl")
A = load("arm_ragnumdual.jsonl")   # 数值路 top-5
B = load("arm_numnarr.jsonl")      # 论述路 top-5

rows = []
for q, it in items.items():
    if q not in A or q not in B:
        continue
    want = set()
    for x in it.get("references", []):
        want |= set(y.replace(",", "") for y in NUMR.findall(x if isinstance(x, str) else ""))
    if not want:
        continue
    # 只在这两臂检索到的候选里找金标会导致循环论证，这里用全库覆盖率的唯一最大值
    cov = {i: len(want & pn) / len(want) for i, pn in enumerate(pnums)}
    best = max(cov.values())
    if best < 0.6:
        continue
    gs = [i for i, c in cov.items() if c == best]
    if len(gs) != 1:
        continue
    gold_did = meta[gs[0]]["doc_id"]
    ra = [did2idx[d] if d in did2idx else -1 for d in A[q]["doc_ids"]]
    rb = [did2idx[d] if d in did2idx else -1 for d in B[q]["doc_ids"]]
    rows.append((gold_did, ra, rb))

print(f"有金标页的题：{len(rows)}")
out = {"n_gold": len(rows), "recall": {}}
for name, idx, key in (("数值路（双路+number CE）", 1, "numeric_dual"),
                       ("论述路（稠密+narrative CE）", 2, "narrative_dense")):
    hits = {1: 0, 3: 0, 5: 0}
    for r in rows:
        top = r[idx]
        if r[0] in [meta[i]["doc_id"] for i in top if i >= 0]:
            pos = [meta[i]["doc_id"] for i in top if i >= 0].index(r[0]) + 1
            for k in (1, 3, 5):
                hits[k] += pos <= k
    n = len(rows)
    out["recall"][key] = {str(k): hits[k] / n for k in (1, 3, 5)}
    print(f"{name:28s} R@1 {100*hits[1]/n:5.1f}%  R@3 {100*hits[3]/n:5.1f}%  R@5 {100*hits[5]/n:5.1f}%")

both = sum(1 for r in rows
           if r[0] in [meta[i]["doc_id"] for i in r[1] if i >= 0]
           and r[0] in [meta[i]["doc_id"] for i in r[2] if i >= 0])
onlya = sum(1 for r in rows
            if r[0] in [meta[i]["doc_id"] for i in r[1] if i >= 0]
            and r[0] not in [meta[i]["doc_id"] for i in r[2] if i >= 0])
onlyb = sum(1 for r in rows
            if r[0] in [meta[i]["doc_id"] for i in r[2] if i >= 0]
            and r[0] not in [meta[i]["doc_id"] for i in r[1] if i >= 0])
print(f"\ntop-5 都命中 {both}｜只数值路 {onlya}｜只论述路 {onlyb}")
out["hit5_both"] = both
out["hit5_numeric_only"] = onlya
out["hit5_narrative_only"] = onlyb
import os
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/retrieval_numeric.json", "w"), indent=2)
print("-> results/retrieval_numeric.json")
