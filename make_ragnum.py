"""把 A15 数值题结果转成 RAGAS 可评的格式（补 contexts / category / gold）。"""
import json

import pyarrow.parquet as pq

import entity as E

if __name__ == "__main__":
    import argparse as _ap
    _ap.ArgumentParser(description="Convert the numeric A15 run into RAGAS-evaluable format (test_num.jsonl).").parse_args()

hold = set(json.load(open("results/label_report.json", encoding="utf-8"))["holdout_tickers"])
ents = E.Entity()
rows = {}
for r in pq.ParquetFile("finder.parquet").read().to_pylist():
    if (r.get("type") or "None") == "None":
        continue
    hit, _ = ents.find(r["text"])
    if hit.intersection(hold):
        rows[r["_id"]] = r

with open("test_num.jsonl", "w", encoding="utf-8") as f:
    for q, r in rows.items():
        f.write(json.dumps({"qid": q, "text": r["text"], "category": r["category"],
                            "gold": r["answer"], "references": r["references"]},
                           ensure_ascii=False) + "\n")
print("test_num.jsonl", len(rows))

pages = {}
for line in open("pages.jsonl", encoding="utf-8"):
    p = json.loads(line)
    pages[p["doc_id"]] = p["text"]

n = 0
with open("arm_ragnum.jsonl", "w", encoding="utf-8") as f:
    for line in open("arm_a15num.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["qid"] not in rows:
            continue
        r["contexts"] = [pages.get(d, "") for d in r["doc_ids"]]
        r["category"] = rows[r["qid"]]["category"]
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n += 1
print("arm_ragnum.jsonl", n)
