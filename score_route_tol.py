"""路由错误对 Tol/EM 的影响。

三种取数方式，避免"叙述式答案数字多、抽不准"这一伪影：
  strict  : 优先 ANSWER: 行，否则取最后一个数字
  contains: 答案文本里是否出现与金标在 Tol 内的数（不依赖抽取）
单位容错：×1 / ×100 / ÷100（百分比口径）
"""
import json
import re

NUM = re.compile(r"-?\d[\d,]*\.?\d+")
ANS = re.compile(r"ANSWER:\s*\$?(-?[\d,]*\.?\d+)", re.I)


def load(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


gold = {q: v["number"] for q, v in load("gold_numbers.jsonl").items()
        if isinstance(v.get("number"), (int, float))}


def tol(g):
    return 1e-4 + 1e-3 * max(abs(g), 1e-12)


def dec(g):
    s = f"{abs(g):.10f}".rstrip("0")
    return len(s.split(".")[1]) if "." in s else 0


def nums(text):
    return [float(x.replace(",", "")) for x in NUM.findall(text or "")]


def extract(text):
    m = ANS.search(text or "")
    if m:
        return float(m.group(1).replace(",", ""))
    ns = nums(text)
    return ns[-1] if ns else None


def hit_strict(text, g):
    p = extract(text)
    if p is None:
        return False, False
    ok_t = any(abs(p * s - g) <= tol(g) for s in (1, 100, 0.01))
    ok_e = any(round(p * s, dec(g)) == round(g, dec(g)) for s in (1, 100, 0.01))
    return ok_t, ok_e


def hit_contains(text, g):
    ns = nums(text)
    return any(abs(p * s - g) <= tol(g) for p in ns for s in (1, 100, 0.01))


def report(name, arm, qids):
    t = e = c = 0
    n = 0
    for q in qids:
        if q not in gold or q not in arm:
            continue
        g = gold[q]
        n += 1
        ok_t, ok_e = hit_strict(arm[q].get("answer"), g)
        t += ok_t
        e += ok_e
        c += hit_contains(arm[q].get("answer"), g)
    print(f"{name:34s} n={n:3d}  Tol {100*t/n:5.1f}%  EM {100*e/n:5.1f}%  含金标数 {100*c/n:5.1f}%")


A = load("arm_ragnumdual.jsonl")   # 数值路（双路+number CE+ANSWER 契约）
B = load("arm_numfn.jsonl")        # 30 道 FN 走论述路
gall = sorted(gold)
fn = sorted(set(B) & set(gold))
rest = [q for q in gall if q not in set(fn)]

print("=== 全 105 道：数值路 ===")
report("数值路（105 题）", A, gall)
print("\n=== 30 道被误判的数值题：两路对比 ===")
report("① 数值路（这些题走对路由时）", A, fn)
report("② 论述路（实际发生：误判后）", B, fn)
print("\n=== 其余 75 道（路由正确的数值题）===")
report("数值路", A, rest)
