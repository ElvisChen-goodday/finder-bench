"""Build the router training/eval set from the FinDER questions.

Label 1 = numeric (the paper's typed arithmetic questions), 0 = narrative.
Split is by company: the 30 held-out companies recorded in results/label_report.json go to
`test`, everything else to `train` — the same split the reranker was trained under, so
no company leaks across either model's boundary.

    python build_route_ds.py            ->  route_ds.jsonl  (5,703 rows: 679 test / 5,024 train)

This file contains benchmark question text, so it is deliberately gitignored; regenerate
it locally instead of redistributing it.
"""
import json

import pyarrow.parquet as pq

import entity as E

OUT = "route_ds.jsonl"
HOLDOUT = "results/label_report.json"


def main():
    hold = set(json.load(open(HOLDOUT, encoding="utf-8"))["holdout_tickers"])
    ents = E.Entity()
    rows = []
    for r in pq.ParquetFile("finder.parquet").read().to_pylist():
        is_num = (r.get("type") or "None") != "None"
        hit, _ = ents.find(r["text"])
        rows.append({"text": r["text"],
                     "label": 1 if is_num else 0,
                     "split": "test" if (hit & hold) else "train"})
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tr = sum(1 for r in rows if r["split"] == "train")
    te = len(rows) - tr
    print(f"{OUT}: {len(rows)} rows — train {tr}, test {te}")


if __name__ == "__main__":
    main()
