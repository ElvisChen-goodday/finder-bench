"""离线评估：扩大关键词规则后，数值题召回 vs 论述题误判率。"""
import json
import re

import pyarrow.parquet as pq

ROWS = pq.ParquetFile("finder.parquet").read().to_pylist()

CAND = {
    "现行规则": r"what (percentage|percent|ratio|fraction)|how much|how many|by what percentage|"
                r"cagr|compound annual|yoy|y/y|qoq|per share|times|fold|margin|rate of|"
                r"increase[d]? by|decrease[d]? by|%\s*(change|of)|delta|"
                r"what was the (total|amount|number)",
    "扩大A": r"%|ratio|rate|margin|per share|per-share|headcount|count|growth|trend|"
             r"change|variance|delta|average|median|increase|decrease|decline|vs\.?|versus|"
             r"how much|how many|number of|from (19|20)\d\d.{0,12}(19|20)\d\d",
    "扩大B": r"%|ratio|rate|margin|per share|per-share|headcount|growth|average|median|"
             r"increase|decrease|decline|vs\.?|versus|how much|how many|"
             r"from (19|20)\d\d.{0,12}(19|20)\d\d",
}

for name, pat in CAND.items():
    rx = re.compile(pat, re.I)
    tp = fp = fn = tn = 0
    for r in ROWS:
        gold = (r.get("type") or "None") != "None"
        pred = bool(rx.search(r["text"]))
        tp += pred and gold
        fp += pred and not gold
        fn += (not pred) and gold
        tn += (not pred) and not gold
    p = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    print(f"{name:8s} 召回 {100*rc:5.1f}%  精度 {100*p:5.1f}%  "
          f"（命中 {tp+fp} 题，其中误判 {fp}）")

print("\n各规则的 FN 与 FP 绝对值（全库 5,703）：")
for name, pat in CAND.items():
    rx = re.compile(pat, re.I)
    fn = sum(1 for r in ROWS if (r.get("type") or "None") != "None" and not rx.search(r["text"]))
    fp = sum(1 for r in ROWS if (r.get("type") or "None") == "None" and rx.search(r["text"]))
    print(f"  {name:8s} FN {fn:4d}   FP {fp:4d}")
