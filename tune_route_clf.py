"""路由分类器调优：不同特征/正则/阈值，以及与强标记规则的并集。"""
import json
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix

STRONG = re.compile(r"%|ratio|tax rate|rate of|margin|per[- ]share|headcount|"
                    r"how much|how many|delta|cagr|yoy|y/y|qoq", re.I)

V = np.load("q_vectors.npy").astype(np.float32)
meta = [json.loads(l) for l in open("q_meta.jsonl", encoding="utf-8")]
y = np.array([0 if m["type"] == "None" else 1 for m in meta], dtype=np.int32)
texts = [m["text"] for m in meta]

hold = set(json.load(open("results/label_report.json", encoding="utf-8"))["holdout_tickers"])
import entity as E
ents = E.Entity()
is_test = np.array([bool(ents.find(t)[0] & hold) for t in texts])

tr, te = ~is_test, is_test
yn, yt = y[tr], y[te]


def report(name, proba, thr):
    pred = (proba >= thr).astype(int)
    acc = (pred == yt).mean()
    tp = int(((pred == 1) & (yt == 1)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    print(f"{name:28s} thr {thr:.2f}  acc {100*acc:5.1f}%  P {100*p:5.1f}%  R {100*r:5.1f}%  "
          f"FP {fp:3d}/{int((yt==0).sum())}  FN {fn:2d}/{int(yt.sum())}")
    return acc, p, r, fp, fn


# 特征 A：仅 BGE
scA = StandardScaler().fit(V[tr])
XA, XAt = scA.transform(V[tr]), scA.transform(V[te])

# 特征 B：BGE + 字符 n-gram TF-IDF
tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=60000)
Ttr = tf.fit_transform([texts[i] for i in np.where(tr)[0]])
Tte = tf.transform([texts[i] for i in np.where(te)[0]])
XB = hstack([csr_matrix(XA), Ttr]).tocsr()
XBt = hstack([csr_matrix(XAt), Tte]).tocsr()

rule_te = np.array([1 if STRONG.search(texts[i]) else 0 for i in np.where(te)[0]], dtype=int)

for name, X, Xt in (("BGE", XA, XAt), ("BGE+charTFIDF", XB, XBt)):
    for C in (0.3, 1.0, 3.0):
        clf = LogisticRegression(max_iter=4000, C=C, class_weight="balanced")
        clf.fit(X, yn)
        proba = clf.predict_proba(Xt)[:, 1]
        for thr in (0.05, 0.10, 0.20, 0.40):
            report(f"{name} C={C}", proba, thr)
        if name == "BGE+charTFIDF" and C == 1.0:
            print("  —— 与强标记规则并集 ——")
            for thr in (0.05, 0.20, 0.40):
                pred = ((proba >= thr) | (rule_te == 1)).astype(int)
                tp = int(((pred == 1) & (yt == 1)).sum())
                fp = int(((pred == 1) & (yt == 0)).sum())
                fn = int(((pred == 0) & (yt == 1)).sum())
                print(f"    union thr {thr:.2f}  acc {100*(pred==yt).mean():5.1f}%  "
                      f"P {100*tp/max(tp+fp,1):5.1f}%  R {100*tp/max(tp+fn,1):5.1f}%  "
                      f"FP {fp:3d}  FN {fn:2d}")
    print()
