"""A15 数值题结果打分：Tol（论文口径）/ EM / 相对误差。

Tol = |pred - gold| <= 1e-4 + 1e-3 * max(|gold|, 1e-12)
EM  = 四舍五入到金标自身小数位后相等
"""
import json

TOL = lambda g: 1e-4 + 1e-3 * max(abs(g), 1e-12)


def decimals(s):
    s = str(s)
    return len(s.split(".")[1]) if "." in s else 0


def main():
    gold = {json.loads(l)["qid"]: json.loads(l)
            for l in open("gold_numbers.jsonl", encoding="utf-8")}
    pred = {json.loads(l)["qid"]: json.loads(l)
            for l in open("arm_a15num.jsonl", encoding="utf-8")}
    q = [k for k in pred if k in gold and isinstance(gold[k].get("number"), (int, float))]
    print(f"可比对 {len(q)} 题")

    ans = [pred[k] for k in q]
    with_num = [x for x in ans if isinstance(x.get("number"), (int, float))]
    tol_hit = em_hit = 0
    rel = []
    by_type = {}
    for k in q:
        g = float(gold[k]["number"])
        p = pred[k].get("number")
        t = pred[k].get("type") or "None"
        st = by_type.setdefault(t, [0, 0, 0])
        st[2] += 1
        if not isinstance(p, (int, float)):
            continue
        ok = abs(p - g) <= TOL(g)
        tol_hit += ok
        st[1] += ok
        dp = decimals(gold[k]["number"])
        st[0] += 1
        em_hit += abs(round(p, dp) - round(g, dp)) < 1e-9
        if g != 0:
            rel.append(abs(p - g) / abs(g))

    n = len(q)
    print(f"给出数值的比例: {100*len(with_num)/n:.1f}%")
    print(f"Tol 命中: {100*tol_hit/n:.1f}%（{tol_hit}/{n}）")
    print(f"EM  命中: {100*em_hit/n:.1f}%")
    if rel:
        rel.sort()
        print(f"相对误差中位 {rel[len(rel)//2]*100:.2f}%｜p75 {rel[int(.75*len(rel))]*100:.2f}%")
    print(f"\n{'类型':14s}{'n':>5s}{'有数':>7s}{'Tol':>8s}")
    for t, (cnt, hit, tot) in sorted(by_type.items(), key=lambda x: -x[1][2]):
        print(f"{t:14s}{tot:5d}{100*cnt/tot:6.0f}%{100*hit/tot:7.0f}%")
    rounds = {}
    for x in ans:
        rounds[x.get("rounds", 0)] = rounds.get(x.get("rounds", 0), 0) + 1
    print(f"\n重解轮次分布: {rounds}")


if __name__ == "__main__":
    main()
