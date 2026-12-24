#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline verification of the shipped finder-bench evidence (stdlib only).

Checks:
  * RAGAS aggregates recomputed from results/ragas_mix679.jsonl == results/metrics.json;
  * per-metric valid counts (context_precision n=604 / 510 / 94) and README anchors;
  * routing statistics recomputed from results/routing_mix679.jsonl;
  * numeric Tol/EM carried in results/metrics.json == README claim;
  * retrieval / judge ablation JSONs (448 / 95 / 105-question studies) are internally
    consistent and their rounded values appear in README;
  * README hardware statement for train_ce.py (40 GB GPU, not 16 GB);
  * every top-level *.py parses with ast.parse.

No corpus, model weights, labels, GPU or API key are needed.
"""
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def load_json(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def load_jsonl(rel):
    return [json.loads(l) for l in (ROOT / rel).open(encoding="utf-8") if l.strip()]


def mean(rows, key):
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


def main():
    checks = 0

    def ok(cond, msg):
        nonlocal checks
        assert cond, msg
        checks += 1

    # ---------- syntax ----------
    py_files = sorted(ROOT.glob("*.py"))
    bad = []
    for p in py_files:
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError as e:
            bad.append(f"{p.name}: {e}")
    ok(py_files and not bad, f"Python syntax errors: {bad[:3]}")
    ok((ROOT / ".github" / "workflows" / "verify.yml").exists(), "missing CI workflow")

    # ---------- main RAGAS / routing / answers ----------
    metrics = load_json("results/metrics.json")
    rg = load_jsonl("results/ragas_mix679.jsonl")
    routing = load_jsonl("results/routing_mix679.jsonl")
    answers = load_jsonl("results/answers_mix679.jsonl")
    ok(len(rg) == 679 and len(routing) == 679 and len(answers) == 679,
       f"row counts rag={len(rg)} routing={len(routing)} answers={len(answers)}")
    ok(metrics["n_questions"] == 679 and metrics["n_numeric_subset"] == 105
       and metrics["n_narrative_subset"] == 574, "metrics subset counts")

    num_ids = {r["qid"] for r in routing if r.get("gold_numeric")}
    ok(len(num_ids) == 105, f"numeric subset ids {len(num_ids)}")
    subsets = {
        "all": rg,
        "narrative_subset": [r for r in rg if r["qid"] not in num_ids],
        "numeric_subset": [r for r in rg if r["qid"] in num_ids],
    }
    expected_n = {
        ("all", "context_precision"): 604,
        ("narrative_subset", "context_precision"): 510,
        ("numeric_subset", "context_precision"): 94,
    }
    for arm, rows in subsets.items():
        for k in ("faithfulness", "context_recall", "context_precision", "answer_correctness"):
            m, n = mean(rows, k)
            ok(abs(metrics["ragas"][arm][k] - m) < 1e-9, f"ragas {arm}.{k} mismatch")
            want_n = expected_n.get((arm, k), len(rows))
            ok(n == want_n, f"valid n {arm}.{k}: {n} != {want_n}")
            ok(metrics.get("ragas_n_valid", {}).get(arm, {}).get(k) == want_n,
               f"metrics ragas_n_valid {arm}.{k}")
    for s in ("0.901", "0.905", "0.569", "0.588", "0.651 (n=604)", "0.696 (n=510)",
              "0.464", "0.461", "0.481", "0.404 (n=94)", "24.8% / 22.9%"):
        ok(s in README, f"README missing {s}")

    # ---------- routing ----------
    rn = [r for r in routing if r.get("route") == "numeric"]
    tp = sum(1 for r in rn if r.get("gold_numeric"))
    ok(len(rn) == 129 and tp == 93 and len(rn) - tp == 36,
       f"routing counts {len(rn)}/{tp}/{len(rn) - tp}")
    rt = metrics["routing"]
    ok(rt["routed_numeric"] == 129 and rt["true_numeric_among_routed"] == 93
       and rt["narrative_misrouted"] == 36, "metrics routing counts")
    ok(abs(rt["recall_on_numeric_subset"] - 93 / 105) < 1e-9, "numeric recall")
    ok(abs(rt["narrative_misroute_rate"] - 36 / 574) < 1e-9, "narrative misroute rate")
    ok("88.6%" in README and "6.3%" in README, "README missing routing percentages")

    # ---------- numeric hard metrics (carried when labels are not shipped) ----------
    nh = metrics["numeric_hard_metrics"]
    ok(nh and nh["n"] == 105 and abs(nh["tol_hit_rate"] - 0.24761904761904763) < 1e-9
       and abs(nh["em_hit_rate"] - 0.22857142857142856) < 1e-9, "numeric hard metrics")

    # ---------- retrieval ablation evidence ----------
    mc = load_json("results/mcnemar.json")
    ok(mc["n_gold"] == 448, "mcnemar n")
    ok(abs(mc["recall"]["narrative"]["5"] - 0.5446428571428571) < 1e-9, "mcnemar narrative R@5")
    ok(mc["mcnemar"]["5"]["p"] < 0.0001, "mcnemar p@5 not significant")
    pool = load_json("results/pool_result_local.json")
    ok(pool["n_gold"] == 448, "pool_result n")
    ok(abs(pool["recall"]["dense60"]["5"] - 0.59375) < 1e-9, "pool dense60 R@5")
    ok(abs(pool["recall"]["dense100"]["5"] - 0.5133928571428571) < 1e-9, "pool dense100 R@5")
    ok(abs(pool["recall"]["union"]["5"] - 0.6383928571428571) < 1e-9, "pool union R@5")
    pure = load_json("results/pure_ce_448.json")
    ok(pure["n_gold"] == 448, "pure_ce n")
    ok(abs(pure["recall"]["narrative_rrf"]["5"] - 0.5446428571428571) < 1e-9, "pure_ce narrative_rrf")
    ok(abs(pure["recall"]["narrative_ce"]["5"] - 0.59375) < 1e-9, "pure_ce narrative_ce")
    rn_num = load_json("results/retrieval_numeric.json")
    ok(rn_num["n_gold"] == 95, "retrieval_numeric n")
    ok(abs(rn_num["recall"]["numeric_dual"]["5"] - 0.4631578947368421) < 1e-9, "numeric dual R@5")
    ok(abs(rn_num["recall"]["narrative_dense"]["5"] - 0.47368421052631576) < 1e-9, "narrative dense R@5")
    for s in ("54.5%", "59.4%", "63.8%", "51.3%", "46.3%", "47.4%"):
        ok(s in README, f"README missing retrieval ablation value {s}")
    ok((ROOT / "results" / "label_report.json").exists()
       and (ROOT / "results" / "clf_meta.json").exists(),
       "missing moved results/label_report.json or results/clf_meta.json")

    # ---------- judge ablation ----------
    ja = load_json("results/judge_ablation.json")
    ok(ja["n"] == 105, "judge_ablation n")
    ok(abs(ja["format_mode"]["tol"] - 0.26666666666666666) < 1e-9, "judge format tol")
    ok(abs(ja["a15_mode"]["tol"] - 0.23809523809523808) < 1e-9, "judge a15 tol")
    ok(abs(ja["paired"]["mcnemar_exact_p"] - 0.5078125) < 1e-9, "judge p")
    for s in ("26.7%", "23.8%", "p=0.51"):
        ok(s in README, f"README missing judge ablation value {s}")

    # ---------- hardware wording ----------
    ok("40 GB" in README and "~33 min on 16 GB" not in README, "README hardware note not fixed")

    print(f"OK: {checks} checks passed "
          f"(RAGAS/routing/numeric evidence + retrieval & judge ablations + README anchors + {len(py_files)} py syntax)")


if __name__ == "__main__":
    main()
