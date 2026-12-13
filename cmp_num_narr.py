"""数值题 105：narrative 单管线 vs 数值双路管线（RAGAS 配对）。"""
import json
import random


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


A = load("batch_ragnumdual.jsonl")  # 数值路：双路 + number CE + ANSWER 契约
B = load("batch_numnarr.jsonl")     # 论述路：稠密 + narrative CE + 论述契约
qs = [q for q in B if q in A]
print(f"配对题数 {len(qs)}\n")
rng = random.Random(9)
K = ["faithfulness", "context_recall", "context_precision", "answer_correctness"]
for k in K:
    a = [A[q][k] for q in qs if isinstance(A[q].get(k), (int, float)) and isinstance(B[q].get(k), (int, float))]
    b = [B[q][k] for q in qs if isinstance(A[q].get(k), (int, float)) and isinstance(B[q].get(k), (int, float))]
    d = [y - x for x, y in zip(a, b)]
    mu = sum(d) / len(d)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(3000))
    lo, hi = bs[75], bs[2925]
    win = sum(1 for x in d if x > 1e-9)
    lose = sum(1 for x in d if x < -1e-9)
    sig = "显著" if (lo > 0 or hi < 0) else ""
    print(f"{k:20s} 数值路 {sum(a)/len(a):.3f}  论述路 {sum(b)/len(b):.3f}  "
          f"差 {mu:+.3f} CI[{lo:+.3f},{hi:+.3f}] 论述更好{win}/更差{lose} {sig}")
