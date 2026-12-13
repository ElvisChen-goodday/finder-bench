"""对比新旧两版数值路答案：找出 Tol 从 24.8% 掉到 4.8% 的原因。"""
import json
import re

ANS = re.compile(r"ANSWER:\s*\$?(-?[\d,]*\.?\d+)", re.I)


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


gold = {q: v["number"] for q, v in load("gold_numbers.jsonl").items()
        if isinstance(v.get("number"), (int, float))}
new = load("arm_b105c.jsonl")
old = load("arm_ragnumdual.jsonl")


def tol(g):
    return 1e-4 + 1e-3 * max(abs(g), 1e-12)


def pick(txt):
    m = ANS.search(txt or "")
    return float(m.group(1).replace(",", "")) if m else None


def ok(p, g):
    return p is not None and any(abs(p * s - g) <= tol(g) for s in (1, 100, 0.01))


show = 0
new_only = old_only = 0
for q, r in new.items():
    g = gold.get(q)
    if g is None:
        continue
    pn, po = pick(r["answer"]), pick(old[q]["answer"]) if q in old else None
    an, ao = ok(pn, g), ok(po, g)
    new_only += an and not ao
    old_only += ao and not an
    if show < 6 and an != ao:
        show += 1
        print(f"{'新对旧错' if an else '新错旧对'}  gold={g}  new={pn}  old={po}")
        print("  Q:", r["question"][:80])
        print("  新:", (r["answer"] or "")[:130].replace("\n", " "))
        print("  旧:", (old[q]["answer"] or "")[:130].replace("\n", " "))
print(f"\n新对旧错 {new_only}｜新错旧对 {old_only}")
