"""题型路由误判的影响：对 574 论述题中"被判成 numeric"的那批做配对分析。

对照臂：
  batch_ragtext.jsonl  = 新架构（auto 路由；误判的走 双路+number CE+数值契约）
  batch_narrtest.jsonl = 旧纯 narrative 管线（全部 574 都走 稠密+narrative CE+论述契约）
两条臂的 qid 完全一致，可逐题配对。
"""
import json
import random
import re

NUM = re.compile(r"-?\d[\d,]*\.?\d+")


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


arch = load("arm_ragtext.jsonl")
A = load("batch_ragtext.jsonl")     # auto 路由
B = load("batch_narrtest.jsonl")    # 纯 narrative
qs = [q for q in A if q in B and q in arch]
print(f"配对题数 {len(qs)}")

mis = [q for q in qs if arch[q]["route"] == "numeric"]
ok = [q for q in qs if arch[q]["route"] == "narrative"]
print(f"误判成 numeric：{len(mis)}（{100*len(mis)/len(qs):.1f}%）｜正确 narrative：{len(ok)}")

K = ["faithfulness", "context_recall", "context_precision", "answer_correctness"]


def mean(xs, k):
    v = [x[k] for x in xs if isinstance(x.get(k), (int, float))]
    return sum(v) / len(v) if v else float("nan"), len(v)


print("\n=== 两组的 RAGAS 均值（新架构）===")
for k in K:
    m, n1 = mean([A[q] for q in mis], k)
    o, n2 = mean([A[q] for q in ok], k)
    print(f"{k:20s} 误判组 {m:.3f} (n={n1})   正确组 {o:.3f} (n={n2})   差 {m-o:+.3f}")

print("\n=== 误判组内部：若走论述契约会怎样（ragtext − narrtest，配对）===")
rng = random.Random(5)
for k in K:
    d = [A[q][k] - B[q][k] for q in mis
         if isinstance(A[q].get(k), (int, float)) and isinstance(B[q].get(k), (int, float))]
    if not d:
        continue
    mu = sum(d) / len(d)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(3000))
    lo, hi = bs[75], bs[2925]
    win, lose = sum(1 for x in d if x > 1e-9), sum(1 for x in d if x < -1e-9)
    print(f"{k:20s} {mu:+.3f}  CI[{lo:+.3f},{hi:+.3f}]  好{win}/坏{lose}  n={len(d)}")

print("\n=== 对 574 总体均值的影响（假设误判全部改为正确路由）===")
for k in K:
    d = [A[q][k] - B[q][k] for q in mis
         if isinstance(A[q].get(k), (int, float)) and isinstance(B[q].get(k), (int, float))]
    cur, _ = mean([A[q] for q in qs], k)
    delta = -sum(d) / len(qs)
    print(f"{k:20s} 当前 {cur:.3f} → 修正后约 {cur+delta:.3f}（{delta:+.3f}）")

print("\n=== 误判题的实际答案形态 ===")
noNum = sum(1 for q in mis if not NUM.search(arch[q]["answer"]))
print(f"被判 numeric 的 {len(mis)} 题里，答案中完全没有数字的：{noNum}（{100*noNum/len(mis):.0f}%）")
short = sum(1 for q in mis if len(arch[q]["answer"]) < 120)
print(f"答案短于 120 字符（被契约压缩）：{short}（{100*short/len(mis):.0f}%）")
