"""105 道数值题：Tol/EM 上，数值路 vs 论述路。"""
import json

from score_route_tol import dec, hit_contains, hit_strict, load, tol  # noqa: F401

gold = {q: v["number"] for q, v in load("gold_numbers.jsonl").items()
        if isinstance(v.get("number"), (int, float))}
A = load("arm_ragnumdual.jsonl")   # 数值路
B = load("arm_numnarr.jsonl")      # 论述路
qs = [q for q in A if q in B and q in gold]


def stat(arm, name):
    t = e = c = n = 0
    for q in qs:
        g = gold[q]
        n += 1
        ok_t, ok_e = hit_strict(arm[q].get("answer"), g)
        t += ok_t
        e += ok_e
        c += hit_contains(arm[q].get("answer"), g)
    print(f"{name:18s} n={n}  Tol {100*t/n:5.1f}%  EM {100*e/n:5.1f}%  含金标数 {100*c/n:5.1f}%")
    return t, e, c, n


print("=== 全部 105 题 ===")
ta, ea, ca, n = stat(A, "数值路")
tb, eb, cb, _ = stat(B, "论述路")
print(f"\n差值（论述 − 数值）：Tol {100*(tb-ta)/n:+.1f}pp  EM {100*(eb-ea)/n:+.1f}pp"
      f"  含金标数 {100*(cb-ca)/n:+.1f}pp")

print("\n=== 只在数值路抽不出来的题上（论述路是否救回）===")
win = lose = 0
for q in qs:
    g = gold[q]
    a_t = hit_strict(A[q].get("answer"), g)[0]
    b_t = hit_strict(B[q].get("answer"), g)[0]
    win += (not a_t) and b_t
    lose += a_t and (not b_t)
print(f"论述路救回 {win} 题｜论述路弄丢 {lose} 题｜净 {win-lose:+d}")
