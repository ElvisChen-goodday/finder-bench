"""配对比较：dual-path vs dense60（数值题 105，同一批答案池）。"""
import json
import random


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


A = load("batch_ragnumv2.jsonl")    # dense60 + number CE
B = load("batch_ragnumdual.jsonl")  # dual-path + number CE
qs = [q for q in A if q in B]
print("配对题数", len(qs))
rng = random.Random(11)
for k in ["faithfulness", "context_recall", "context_precision", "answer_correctness"]:
    d = [B[q][k] - A[q][k] for q in qs
         if isinstance(A[q].get(k), (int, float)) and isinstance(B[q].get(k), (int, float))]
    mean = sum(d) / len(d)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(3000))
    lo, hi = bs[int(0.025 * 3000)], bs[int(0.975 * 3000)]
    win = sum(1 for x in d if x > 1e-9)
    lose = sum(1 for x in d if x < -1e-9)
    print(f"{k:20s} dual−dense {mean:+.3f}  95%CI [{lo:+.3f},{hi:+.3f}]  好{win}/坏{lose}  n={len(d)}")
