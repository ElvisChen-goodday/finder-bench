"""只重算 context_precision（公式修正后），两臂各 200 题 → 更新 batch_{arm}.jsonl 与 summary。

用法：python rescore_precision.py [--n 200]
"""
import argparse
import json
import time
from pathlib import Path

import q4
import ragas_batch as B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    gold = {json.loads(l)["qid"]: json.loads(l) for l in open("sampled_qual.jsonl", encoding="utf-8")}

    for arm in ("gold", "ret"):
        rows = [json.loads(l) for l in open(f"arm_{arm}.jsonl", encoding="utf-8")
                if json.loads(l)["answer"]][: a.n]
        scores = {}
        t0 = time.time()
        for i, r in enumerate(rows, 1):
            ref = gold[r["qid"]]["gold"]
            s, _ = B.context_precision(r["question"], ref, r["contexts"])
            if s is not None:
                scores[r["qid"]] = s
            if i % 40 == 0:
                print(f"  {arm} {i}/{len(rows)}｜{(time.time()-t0)/60:.1f} min", flush=True)

        path = Path(f"batch_{arm}.jsonl")
        recs = [json.loads(l) for l in path.open(encoding="utf-8")]
        for r in recs:
            if r["qid"] in scores:
                r["context_precision"] = scores[r["qid"]]
        with path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        keys = ["faithfulness", "context_recall", "context_precision", "answer_correctness"]
        summ = {"arm": arm, "n": len(recs), "judge": q4.MODEL, "generator": q4.MODEL,
                "impl": "ragas-equivalent batched (precision fixed: AP over hit positions)",
                "scores": {k: sum(x[k] for x in recs if isinstance(x.get(k), (int, float))) /
                              max(1, sum(1 for x in recs if isinstance(x.get(k), (int, float))))
                           for k in keys},
                "coverage": {k: sum(1 for x in recs if isinstance(x.get(k), (int, float))) for k in keys}}
        json.dump(summ, open(f"batch_summary_{arm}.json", "w"), ensure_ascii=False, indent=2)
        print(f"{arm} 完成：precision {summ['scores']['context_precision']:.3f}"
              f"（重算 {len(scores)} 题）", flush=True)


if __name__ == "__main__":
    main()
