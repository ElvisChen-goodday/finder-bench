"""训练题型分类器（BGE-M3 向量 + 逻辑回归），按公司切分，阈值按代价调。

测试集 = 30 家留出公司的 679 题（574 论述 + 105 数值）。
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

V = np.load("q_vectors.npy").astype(np.float32)
meta = [json.loads(l) for l in open("q_meta.jsonl", encoding="utf-8")]
y = np.array([0 if m["type"] == "None" else 1 for m in meta], dtype=np.int32)  # 1 = 数值

hold = set(json.load(open("results/label_report.json", encoding="utf-8"))["holdout_tickers"])
import entity as E
ents = E.Entity()
is_test = np.array([bool(ents.find(m["text"])[0] & hold) for m in meta])

print(f"总 {len(y)}｜训练 {int((~is_test).sum())}（数值 {y[~is_test].sum()}）"
      f"｜测试 {int(is_test.sum())}（数值 {y[is_test].sum()}）")

# 归一化（BGE 向量已 L2 归一，这里再标准化提升线性模型稳定性）
sc = StandardScaler().fit(V[~is_test])
Xn, Xt = sc.transform(V[~is_test]), sc.transform(V[is_test])
yn, yt = y[~is_test], y[is_test]

clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
clf.fit(Xn, yn)

proba = clf.predict_proba(Xt)[:, 1]
print("\n阈值扫描（阈值越高越少判 numeric）：")
print(f"{'thr':>5s}{'acc':>8s}{'P(num)':>9s}{'R(num)':>9s}{'判numeric':>10s}{'FP':>6s}{'FN':>6s}")
best = None
for thr in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
    pred = (proba >= thr).astype(int)
    acc = (pred == yt).mean()
    p, r, _, _ = precision_recall_fscore_support(yt, pred, average="binary", zero_division=0)
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    print(f"{thr:5.2f}{100*acc:7.1f}%{100*p:8.1f}%{100*r:8.1f}%{int(pred.sum()):10d}{fp:6d}{fn:6d}")
    if thr == 0.40:
        best = (thr, acc, p, r, fp, fn)

print(f"\n训练集拟合：acc {(clf.predict(Xn)==yn).mean():.3f}（用于看是否过拟合）")
np.save("q_proba_test.npy", proba)
np.save("q_y_test.npy", yt)
json.dump({"n_train": int((~is_test).sum()), "n_test": int(is_test.sum()),
           "train_acc": float((clf.predict(Xn) == yn).mean())},
          open("results/clf_meta.json", "w"), indent=1)
