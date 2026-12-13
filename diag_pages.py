"""对比两版数值路的 top-5 页与答案形态。"""
import json


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


new = load("arm_b105c.jsonl")
old = load("arm_ragnumdual.jsonl")
cand = load("cand_b105c.jsonl")

same = 0
overlaps = []
for i, (q, r) in enumerate(new.items()):
    o = old.get(q)
    if not o:
        continue
    a, b = set(r["doc_ids"]), set(o["doc_ids"])
    ov = len(a & b)
    overlaps.append(ov)
    same += ov == 5
    if i < 5:
        print(f"Q: {r['question'][:60]}")
        print("  new:", r["doc_ids"], " cand:", len(cand[q]["cand"]))
        print("  old:", o["doc_ids"])
print(f"\n完全相同的 top-5：{same}/{len(overlaps)}｜平均重叠 {sum(overlaps)/len(overlaps):.2f}/5")
