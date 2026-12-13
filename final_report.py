"""679 混合全量跑（DeBERTa 路由）最终报告：整体 / 分子集 / Tol·EM / 路由统计。"""
import json
import re

ANS = re.compile(r"ANSWER:\s*\$?(-?[\d,]*\.?\d+)", re.I)


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


K = ["faithfulness", "context_recall", "context_precision", "answer_correctness"]
R = load("batch_mix679.jsonl")
A = load("arm_mix679.jsonl")
C = load("cand_mix679.jsonl")
num_ids = set(load("test_num.jsonl"))
gold_num = {q: v["number"] for q, v in load("gold_numbers.jsonl").items()
            if isinstance(v.get("number"), (int, float))}


def mean(rows, k):
    v = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
    return (sum(v) / len(v)) if v else float("nan")


def block(name, ids):
    rows = [R[q] for q in ids if q in R]
    print(f"{name:22s} n={len(rows):3d}  " +
          "  ".join(f"{k[:9]} {mean(rows,k):.3f}" for k in K))


allq = [q for q in R]
print("=== RAGAS 四指标 ===")
block("全体 679", allq)
block("论述子集 574", [q for q in allq if q not in num_ids])
block("数值子集 105", [q for q in allq if q in num_ids])

print("\n=== 数值子集 Tol / EM（105 题）===")


def tol(g):
    return 1e-4 + 1e-3 * max(abs(g), 1e-12)


def dec(g):
    s = f"{abs(g):.10f}".rstrip("0")
    return len(s.split(".")[1]) if "." in s else 0


t = e = ansline = 0
n = 0
for q in allq:
    if q not in num_ids or q not in gold_num:
        continue
    g = gold_num[q]
    n += 1
    m = ANS.search(A.get(q, {}).get("answer") or "")
    ansline += bool(m)
    if not m:
        continue
    p = float(m.group(1).replace(",", ""))
    t += any(abs(p * s - g) <= tol(g) for s in (1, 100, 0.01))
    e += any(round(p * s, dec(g)) == round(g, dec(g)) for s in (1, 100, 0.01))
print(f"n={n}  ANSWER 行 {ansline}/{n} = {100*ansline/n:.1f}%  "
      f"Tol {100*t/n:.1f}%  EM {100*e/n:.1f}%")

print("\n=== 路由统计（DeBERTa 两版平均，thr 0.5）===")
routed_num = [q for q in C if C[q]["rt"] == "numeric"]
tp = sum(1 for q in routed_num if q in num_ids)
num_total = sum(1 for q in C if q in num_ids)
print(f"判 numeric {len(routed_num)} 题：其中真数值 {tp}（precision {100*tp/len(routed_num):.1f}%）"
      f"，误判论述 {len(routed_num)-tp}")
print(f"数值题 {num_total}：判对 {tp}（recall {100*tp/num_total:.1f}%），漏判 {num_total-tp}")
print(f"论述题 {len(C)-num_total}：误判 {len(routed_num)-tp}"
      f"（{100*(len(routed_num)-tp)/(len(C)-num_total):.1f}%）")

print("\n=== 判官 ===")
jf = sum(1 for q in A if (A[q].get("judge") or {}).get("verdict") == "FIX")
rd = sum((A[q].get("rounds") or 0) for q in A)
print(f"FIX {jf}｜重解轮次 {rd}")
