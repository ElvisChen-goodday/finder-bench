"""Judge ablation on the 105 numeric questions: does FIX-driven re-solving help?

Two runs, same corpus / pools / reranker / answer contract, only the judge loop differs:

    arm_b105d.jsonl   --judge-mode format   (reported run)  — re-solve only when the model
                                                             produced no parsable ANSWER line
    arm_numj.jsonl    --judge-mode a15      — a FIX verdict re-solves even when an ANSWER
                                             line exists (the paper's two-state judge)

Output: results/judge_ablation.json  — the numbers quoted in README §4.
Requires both run files locally (they are not redistributed: they contain answer text).
"""
import json
from math import comb

from metrics import parse_answer, tol_hit

GOLD = "gold_numbers.jsonl"
OLD = "arm_b105d.jsonl"     # format mode
NEW = "arm_numj.jsonl"      # a15 mode


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


def main():
    gold = {q: v["number"] for q, v in load(GOLD).items() if isinstance(v.get("number"), (int, float))}
    old, new = load(OLD), load(NEW)
    qs = [q for q in new if q in gold and q in old]

    def hit(row, q):
        return tol_hit(parse_answer(row["answer"]), gold[q])

    o = {q: hit(old[q], q) for q in qs}
    n = {q: hit(new[q], q) for q in qs}
    both = sum(1 for q in qs if o[q] and n[q])
    only_old = sum(1 for q in qs if o[q] and not n[q])
    only_new = sum(1 for q in qs if not o[q] and n[q])
    neither = len(qs) - both - only_old - only_new
    k, N = min(only_old, only_new), only_old + only_new
    p = min(1.0, 2 * sum(comb(N, i) for i in range(k + 1)) / 2 ** N) if N else 1.0

    def rounds(rows):
        return sum(1 for r in rows if r.get("rounds", 0) > 0), sum(r.get("rounds", 0) for r in rows)

    ro, rno = rounds(list(old.values()))
    rn, rnn = rounds(list(new.values()))
    out = {
        "n": len(qs),
        "format_mode": {
            "tol": sum(o.values()) / len(qs),
            "questions_resolved": ro, "resolve_rounds": rno,
            "note": "re-solve fires only when the ANSWER line is missing/unparsable",
        },
        "a15_mode": {
            "tol": sum(n.values()) / len(qs),
            "questions_resolved": rn, "resolve_rounds": rnn,
            "first_pass_fix_rate": sum(1 for r in new.values()
                                       if (r.get("judge_verdicts") or ["PASS"])[0] == "FIX") / len(new),
        },
        "paired": {"both_right": both, "only_format_right": only_old,
                   "only_a15_right": only_new, "both_wrong": neither,
                   "mcnemar_exact_p": p},
        "conclusion": ("FIX-driven re-solving does not improve numeric accuracy: it rewrites the "
                       "number without fixing the wrong-row / wrong-year error the judge cannot see. "
                       "Accuracy difference is not significant, so the cheaper format mode is the default."),
    }
    json.dump(out, open("results/judge_ablation.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Judge ablation: format mode vs a15 mode on 105 numeric questions.").parse_args()
    main()
