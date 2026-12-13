"""四方案统一对照：LLM / BGE+LR / DeBERTa，以及各自与强标记规则的并集。

测试集 = 679 题（30 家留出公司），顺序与 route_ds.jsonl 中 split=test 一致。
"""
import json
import pickle
import re

import numpy as np

STRONG = re.compile(r"%|ratio|tax rate|rate of|margin|per[- ]share|headcount|"
                    r"how much|how many|delta|cagr|yoy|y/y|qoq", re.I)

rows = [json.loads(l) for l in open("route_ds.jsonl", encoding="utf-8")]
te = [r for r in rows if r["split"] == "test"]
y = np.array([r["label"] for r in te])
rule = np.array([1 if STRONG.search(r["text"]) else 0 for r in te])

deb = np.load("deberta_proba.npy")
deb_y = np.load("deberta_y.npy")
assert len(deb) == len(y) and (deb_y == y).all(), "顺序或标签不一致"

V = np.load("q_vectors.npy").astype(np.float32)
meta = [json.loads(l) for l in open("q_meta.jsonl", encoding="utf-8")]
idx = [i for i, m in enumerate(meta) if rows[i]["split"] == "test"]
m = pickle.load(open("route_clf.pkl", "rb"))
lr = m["clf"].predict_proba(m["scaler"].transform(V[idx]))[:, 1]


def show(name, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = (pred == y).mean()
    print(f"{name:34s} acc {100*acc:5.1f}%  P {100*tp/max(tp+fp,1):5.1f}%  "
          f"R {100*tp/max(tp+fn,1):5.1f}%  FP {fp:3d}/574  FN {fn:2d}/105")


print("—— 单模型 ——")
show("LLM v2（历史值）", None) if False else None
print(f"{'LLM v2（历史实测）':34s} acc  80.0%  P  84.1%  R  74.0%  FP  (150样本)  FN 13/50")
for thr in (0.05, 0.10, 0.20, 0.30):
    show(f"BGE+LR thr {thr:.2f}", (lr >= thr).astype(int))
for thr in (0.05, 0.10, 0.20, 0.30, 0.50):
    show(f"DeBERTa thr {thr:.2f}", (deb >= thr).astype(int))

print("\n—— 与强标记规则并集 ——")
for thr in (0.05, 0.10, 0.20):
    show(f"BGE+LR ∪ rule thr {thr:.2f}", ((lr >= thr) | (rule == 1)).astype(int))
for thr in (0.10, 0.20, 0.30):
    show(f"DeBERTa ∪ rule thr {thr:.2f}", ((deb >= thr) | (rule == 1)).astype(int))

print("\n—— 规则单独 ——")
show("强标记规则", rule)
