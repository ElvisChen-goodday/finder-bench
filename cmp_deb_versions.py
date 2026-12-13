"""两版 DeBERTa（偏置 1.6 / 平衡 1.0）+ 平均集成 + 规则并集，按文本误判排序对照。"""
import json
import re

import numpy as np

STRONG = re.compile(r"%|ratio|tax rate|rate of|margin|per[- ]share|headcount|"
                    r"how much|how many|delta|cagr|yoy|y/y|qoq", re.I)

rows = [json.loads(l) for l in open("route_ds.jsonl", encoding="utf-8")]
te = [r for r in rows if r["split"] == "test"]
y = np.array([r["label"] for r in te])
rule = np.array([1 if STRONG.search(r["text"]) else 0 for r in te])

bias = np.load("deberta_proba.npy")
bal = np.load("deberta_bal_proba.npy")
avg = (bias + bal) / 2


def row(name, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    print(f"{name:30s} 文本误判 {fp:3d}/574 ({100*fp/574:4.1f}%)  数值漏判 {fn:2d}/105 "
          f"({100*fn/105:4.1f}%)  召回 {100*tp/105:5.1f}%  文本正确 {100*(574-fp)/574:5.1f}%")
    return fp, fn


print("按『文本误判最少』排序：")
res = []
for nm, p in (("偏置1.6", bias), ("平衡1.0", bal), ("两版平均", avg)):
    for thr in (0.05, 0.10, 0.20, 0.30, 0.50, 0.70):
        fp, fn = row(f"{nm} thr {thr:.2f}", (p >= thr).astype(int))
        res.append((fp, fn, f"{nm} thr {thr:.2f}"))

print("\n按『文本误判最少』的并集（含强标记规则）：")
for nm, p in (("偏置1.6", bias), ("平衡1.0", bal), ("两版平均", avg)):
    for thr in (0.20, 0.50):
        row(f"{nm} ∪ rule thr {thr:.2f}", ((p >= thr) | (rule == 1)).astype(int))

print("\n—— 帕累托前沿（同样漏判下文本误判最少）——")
res.sort(key=lambda x: (x[1], x[0]))
best = -1
for fp, fn, nm in res:
    if fp > best:
        print(f"  漏判 {fn:2d} → 文本误判 {fp:3d}  [{nm}]")
        best = fp
