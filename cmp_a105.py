"""数值题：路由版（a105）vs 强制数值路（b105d）配对比较。"""
import json
import random


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


A = load("batch_a105.jsonl")      # 路由版
B = load("batch_b105d.jsonl")     # 强制数值路
qs = [q for q in A if q in B]
print(f"配对题数 {len(qs)}")
rng = random.Random(21)
K = ["faithfulness", "context_recall", "context_precision", "answer_correctness"]
for k in K:
    a = [A[q][k] for q in qs if isinstance(A[q].get(k), (int, float)) and isinstance(B[q].get(k), (int, float))]
    b = [B[q][k] for q in qs if isinstance(A[q].get(k), (int, float)) and isinstance(B[q].get(k), (int, float))]
    d = [x - y for x, y in zip(a, b)]
    mu = sum(d) / len(d)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(3000))
    lo, hi = bs[75], bs[2925]
    win = sum(1 for x in d if x > 1e-9)
    lose = sum(1 for x in d if x < -1e-9)
    sig = "显著" if (lo > 0 or hi < 0) else ""
    print(f"{k:20s} 路由 {sum(a)/len(a):.3f}  强制数值 {sum(b)/len(b):.3f}  "
          f"差 {mu:+.3f} CI[{lo:+.3f},{hi:+.3f}] 路由更好{win}/更差{lose} {sig}")
