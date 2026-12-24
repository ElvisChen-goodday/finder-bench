"""Recompute results/metrics.json from the shipped files plus the benchmark labels.

The FinDER labels are not redistributed here. Fetch them from the original
release, save as `gold_numbers.jsonl` (one JSON object per line with `qid` and a
numeric `number` field), then:

    python rescore.py                    # writes results/metrics.json
    python rescore.py --labels path.jsonl

Without labels the RAGAS aggregates and routing statistics are still recomputed;
only Tol/EM are skipped.
"""
import argparse
import json
import os

from metrics import em_hit, parse_answer, tol_hit

K = ["faithfulness", "context_recall", "context_precision", "answer_correctness"]


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


def mean(rows, k):
    v = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
    return sum(v) / len(v) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default="results/answers_mix679.jsonl")
    ap.add_argument("--ragas", default="results/ragas_mix679.jsonl")
    ap.add_argument("--labels", default="gold_numbers.jsonl")
    ap.add_argument("--routing", default="results/routing_mix679.jsonl")
    ap.add_argument("--out", default="results/metrics.json")
    a = ap.parse_args()

    ans, rg = load(a.answers), load(a.ragas)
    routed = load(a.routing) if os.path.exists(a.routing) else {}
    num_ids = set(routed) and {q for q, r in routed.items() if r.get("gold_numeric")}

    all_q = list(rg)
    subsets = {
        "all": all_q,
        "narrative_subset": [q for q in all_q if q not in num_ids],
        "numeric_subset": [q for q in all_q if q in num_ids],
    }
    metrics = {
        "n_questions": len(all_q),
        "n_numeric_subset": len(num_ids) if num_ids else None,
        "n_narrative_subset": (len(routed) - len(num_ids)) if num_ids else None,
        "ragas": {
            "all": {k: mean([rg[q] for q in all_q], k) for k in K},
            "narrative_subset": {k: mean([rg[q] for q in all_q if q not in num_ids], k) for k in K},
            "numeric_subset": {k: mean([rg[q] for q in all_q if q in num_ids], k) for k in K},
        },
        "ragas_n_valid": {
            name: {k: sum(1 for q in qs if isinstance(rg[q].get(k), (int, float)))
                   for k in K}
            for name, qs in subsets.items()
        },
    }

    if routed:
        rn = [q for q, r in routed.items() if r.get("route") == "numeric"]
        tp = sum(1 for q in rn if q in num_ids)
        n_num = len(num_ids)
        n_nar = len(routed) - n_num
        metrics["routing"] = {
            "routed_numeric": len(rn),
            "true_numeric_among_routed": tp,
            "precision_on_numeric_route": tp / len(rn) if rn else None,
            "recall_on_numeric_subset": tp / n_num if n_num else None,
            "narrative_misrouted": len(rn) - tp,
            "narrative_misroute_rate": (len(rn) - tp) / n_nar if n_nar else None,
        }

    if os.path.exists(a.labels):
        gold = {q: v["number"] for q, v in load(a.labels).items()
                if isinstance(v.get("number"), (int, float))}
        t = e = n = line = 0
        for q, g in gold.items():
            n += 1
            pred = parse_answer(ans.get(q, {}).get("answer"))
            line += pred is not None
            t += tol_hit(pred, g)
            e += em_hit(pred, g)
        metrics["numeric_hard_metrics"] = {
            "n": n, "answer_line_coverage": line / n,
            "tol_hit_rate": t / n, "em_hit_rate": e / n,
        }
    else:
        # Never null out the paper-facing numbers: carry the shipped values through and say so.
        # With a custom --out, fall back to the canonical shipped metrics.json for the carry-over.
        prev_src = a.out if os.path.exists(a.out) else "results/metrics.json"
        prev = None
        if os.path.exists(prev_src):
            prev = json.load(open(prev_src, encoding="utf-8")).get("numeric_hard_metrics")
        metrics["numeric_hard_metrics"] = prev
        metrics["note"] = (f"labels not found at {a.labels}: Tol/EM were NOT recomputed. "
                           f"The block above is carried over from {prev_src}.")
        print(f"[skip] Tol/EM: labels not found at {a.labels}\n"
              f"       carrying over the shipped values; writing {a.out} unchanged in that block.\n"
              f"       To recompute: fetch the FinDER labels (README §5).")
        if a.out == ap.get_default("out"):
            a.out = "results/metrics_nolabel.json"
            print(f"       -> writing a partial copy to {a.out} (results/metrics.json left alone)")

    json.dump(metrics, open(a.out, "w"), indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
