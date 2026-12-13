"""反向误判代价：30 道数值题（被判成 narrative）走两套路径的配对比较。"""
import json
import random


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


A = load("batch_ragnumdual.jsonl")   # 数值路：双路 + number CE + ANSWER 契约
B = load("batch_numfn.jsonl")        # 论述路：稠密 + narrative CE + 论述契约
qs = [q for q in B if q in A]
print(f"配对题数 {len(qs)}\n")

K = ["faithfulness", "context_recall", "context_precision", "answer_correctness"]
rng = random.Random(3)
for k in K:
    a = [A[q][k] for q in qs if isinstance(A[q].get(k), (int, float)) and isinstance(B[q].get(k), (int, float))]
    b = [B[q][k] for q in qs if isinstance(A[q].get(k), (int, float)) and isinstance(B[q].get(k), (int, float))]
    d = [y - x for x, y in zip(a, b)]
    mu = sum(d) / len(d)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(3000))
    lo, hi = bs[75], bs[2925]
    win, lose = sum(1 for x in d if x > 1e-9), sum(1 for x in d if x < -1e-9)
    print(f"{k:20s} 数值路 {sum(a)/len(a):.3f}  论述路 {sum(b)/len(b):.3f}  "
          f"差 {mu:+.3f} CI[{lo:+.3f},{hi:+.3f}]  论述更好{win}/更差{lose}  n={len(d)}")
