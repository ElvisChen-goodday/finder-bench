"""Build the shipped evidence: strip benchmark text, keep our outputs + scores.

Inputs (local, NOT shipped):   arm_mix679.jsonl  batch_mix679.jsonl  cand_mix679.jsonl  gold_numbers.jsonl
Outputs (shipped):             results/answers_mix679.jsonl  results/ragas_mix679.jsonl  results/metrics.json
"""
import json
import os

from metrics import em_hit, parse_answer, tol_hit

if __name__ == "__main__":
    import argparse as _ap
    _ap.ArgumentParser(description="Strip benchmark text from the run files and write results/*.jsonl + metrics.json.").parse_args()

OUT = "results"
os.makedirs(OUT, exist_ok=True)


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


REQUIRED = {
    "arm_mix679.jsonl": "python run_batch.py ... --tag mix679            (step 5)",
    "batch_mix679.jsonl": "python ragas_batch.py --arm mix679 ...        (step 5)",
    "cand_mix679.jsonl": "written by run_batch.py phase A               (step 5)",
    "gold_numbers.jsonl": "python gold_numbers.py                       (step 2)",
}
missing = [f for f in REQUIRED if not os.path.exists(f)]
if missing:
    raise SystemExit(
        "export_results.py needs the run files, which are not shipped:\n"
        + "\n".join(f"  {f:20s} <- {REQUIRED[f]}" for f in missing)
        + "\nIf you only want the published RAGAS aggregates, run: python rescore.py")

arm = load("arm_mix679.jsonl")
ragas = load("batch_mix679.jsonl")
cand = load("cand_mix679.jsonl")
if not os.path.exists("gold_numbers.jsonl"):
    raise SystemExit(
        "gold_numbers.jsonl is missing: the numeric gold values come from the dataset, "
        "not from this repo.\n"
        "  build it first:  python gold_numbers.py   (needs finder.parquet + Q4_BASE, cached)\n"
        "  or run rescore.py instead, which recomputes the RAGAS aggregates without the labels.")
gold = {q: v["number"] for q, v in load("gold_numbers.jsonl").items()
        if isinstance(v.get("number"), (int, float))}

# 1) answers: drop question text and retrieved page text (EDGAR + FinDER licence boundary)
with open(f"{OUT}/answers_mix679.jsonl", "w", encoding="utf-8") as f:
    for q, r in arm.items():
        f.write(json.dumps({
            "qid": q,
            "route": r.get("route"),
            "route_confidence": r.get("conf"),
            "pool": r.get("pool"),
            "retrieved_doc_ids": r.get("doc_ids"),
            "answer": r.get("answer"),
            "judge": r.get("judge"),
            "judge_mode": r.get("judge_mode"),
            "judge_verdicts": r.get("judge_verdicts"),
            "judge_rounds": r.get("rounds"),
        }, ensure_ascii=False) + "\n")

# 2) per-row RAGAS scores
K = ["faithfulness", "context_recall", "context_precision", "answer_correctness"]
with open(f"{OUT}/ragas_mix679.jsonl", "w", encoding="utf-8") as f:
    for q, r in ragas.items():
        row = {"qid": q}
        row.update({k: r.get(k) for k in K})
        f.write(json.dumps(row) + "\n")

# 3) routing + which subset each id belongs to (boolean only, no questions/gold)
with open(f"{OUT}/routing_mix679.jsonl", "w", encoding="utf-8") as f:
    for q, r in cand.items():
        f.write(json.dumps({"qid": q, "route": r.get("rt"), "pool": r.get("pool"),
                            "gold_numeric": q in gold}) + "\n")

# 4) aggregates (recomputed from the files above, never hand-typed)
ans = {json.loads(l)["qid"]: json.loads(l) for l in open(f"{OUT}/answers_mix679.jsonl", encoding="utf-8")}
rg = {json.loads(l)["qid"]: json.loads(l) for l in open(f"{OUT}/ragas_mix679.jsonl", encoding="utf-8")}


def mean(rows, k):
    v = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
    return sum(v) / len(v) if v else None


num_ids = set(gold)
all_q = list(rg)
ragas_all = {k: mean([rg[q] for q in all_q], k) for k in K}
ragas_nar = {k: mean([rg[q] for q in all_q if q not in num_ids], k) for k in K}
ragas_num = {k: mean([rg[q] for q in all_q if q in num_ids], k) for k in K}

t = e = n = ansline = 0
for q in gold:
    n += 1
    pred = parse_answer(ans.get(q, {}).get("answer"))
    ansline += pred is not None
    t += tol_hit(pred, gold[q])
    e += em_hit(pred, gold[q])

routed_num = [q for q in cand if cand[q]["rt"] == "numeric"]
tp = sum(1 for q in routed_num if q in num_ids)
n_num = len(num_ids)
n_nar = len(cand) - n_num

metrics = {
    "n_questions": len(cand),
    "n_numeric_subset": n_num,
    "n_narrative_subset": n_nar,
    "ragas": {"all": ragas_all, "narrative_subset": ragas_nar, "numeric_subset": ragas_num},
    "numeric_hard_metrics": {
        "n": n,
        "answer_line_coverage": ansline / n,
        "tol_hit_rate": t / n,
        "em_hit_rate": e / n,
    },
    "routing": {
        "routed_numeric": len(routed_num),
        "true_numeric_among_routed": tp,
        "precision_on_numeric_route": tp / len(routed_num) if routed_num else None,
        "recall_on_numeric_subset": tp / n_num if n_num else None,
        "narrative_misrouted": len(routed_num) - tp,
        "narrative_misroute_rate": (len(routed_num) - tp) / n_nar if n_nar else None,
    },
}
json.dump(metrics, open(f"{OUT}/metrics.json", "w"), indent=2)
print(json.dumps(metrics, indent=2))
