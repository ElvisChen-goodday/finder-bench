"""数值路新架构（A15 双路 + number CE + 混合契约 + 判官）结果体检。"""
import json
import re

ANS = re.compile(r"ANSWER:\s*\$?(-?[\d,]*\.?\d+)", re.I)


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


gold = {q: v["number"] for q, v in load("gold_numbers.jsonl").items()
        if isinstance(v.get("number"), (int, float))}
arm = load("arm_a105b.jsonl")


def tol(g):
    return 1e-4 + 1e-3 * max(abs(g), 1e-12)


def dec(g):
    s = f"{abs(g):.10f}".rstrip("0")
    return len(s.split(".")[1]) if "." in s else 0


n = len(arm)
has_ans = jt = rounds_used = 0
t = e = 0
for q, r in arm.items():
    m = ANS.search(r.get("answer") or "")
    has_ans += bool(m)
    jd = r.get("judge") or {}
    if jd and jd.get("verdict") == "FIX":
        jt += 1
    rounds_used += r.get("rounds") or 0
    g = gold.get(q)
    if g is None or not m:
        continue
    p = float(m.group(1).replace(",", ""))
    t += any(abs(p * s - g) <= tol(g) for s in (1, 100, 0.01))
    e += any(round(p * s, dec(g)) == round(g, dec(g)) for s in (1, 100, 0.01))

print(f"题数 {n}")
print(f"ANSWER 行覆盖      {has_ans}/{n} = {100*has_ans/n:.1f}%")
print(f"判官判 FIX 首轮     {jt}/{n} = {100*jt/n:.1f}%")
print(f"重解轮次合计         {rounds_used}（0 轮 = 一次过）")
nn = sum(1 for q in arm if q in gold)
print(f"Tol                {100*t/nn:.1f}%  ({t}/{nn})")
print(f"EM                 {100*e/nn:.1f}%  ({e}/{nn})")
