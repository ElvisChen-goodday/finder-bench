"""训练并保存路由分类器（BGE-M3 + 逻辑回归），供 route.py 直接加载。"""
import json
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

V = np.load("q_vectors.npy").astype(np.float32)
meta = [json.loads(l) for l in open("q_meta.jsonl", encoding="utf-8")]
y = np.array([0 if m["type"] == "None" else 1 for m in meta], dtype=np.int32)
texts = [m["text"] for m in meta]

hold = set(json.load(open("results/label_report.json", encoding="utf-8"))["holdout_tickers"])
import entity as E
ents = E.Entity()
is_test = np.array([bool(ents.find(t)[0] & hold) for t in texts])

sc = StandardScaler().fit(V[~is_test])
clf = LogisticRegression(max_iter=4000, C=0.3, class_weight="balanced")
clf.fit(sc.transform(V[~is_test]), y[~is_test])

proba = clf.predict_proba(sc.transform(V[is_test]))[:, 1]
yt = y[is_test]
for thr in (0.05, 0.10, 0.20):
    pred = (proba >= thr).astype(int)
    tp = int(((pred == 1) & (yt == 1)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    print(f"thr {thr:.2f} acc {100*(pred==yt).mean():5.1f}%  "
          f"P {100*tp/max(tp+fp,1):5.1f}%  R {100*tp/max(tp+fn,1):5.1f}%  FP {fp} FN {fn}")

pickle.dump({"scaler": sc, "clf": clf, "thr": 0.05}, open("route_clf.pkl", "wb"))
print("→ route_clf.pkl")
