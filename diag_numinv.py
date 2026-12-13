"""数字倒排可行性诊断：题面数字的 document frequency 与定位精度。

回答两个问题：
  1) 题面里的数字有多少是"高选择性"的（df 小），多少是垃圾（年份/整数，df 上千）
  2) 只用低 df 数字反查，命中的页里有多少真的覆盖金标证据
"""
import json
import pickle
import re
from collections import Counter

import numpy as np

NUMQ = re.compile(r"\d[\d,]*(?:\.\d+)?")
NUMR = re.compile(r"-?\d[\d,]*\.?\d+")


def norm(x):
    return x.replace(",", "").rstrip(".")


def main(n=200, THR=20):
    items = [json.loads(l) for l in open("sampled_qual.jsonl", encoding="utf-8")][:n]
    pages = [json.loads(l) for l in open("pages.jsonl", encoding="utf-8")]
    pnums = pickle.loads(open("page_nums.pkl", "rb").read())     # 已经是 set of strings
    # 统一去逗号
    print("整理页号数字索引…", flush=True)
    pn = []
    for s in pnums:
        pn.append({norm(x) for x in s})

    # 题面数字
    qnums = []
    for it in items:
        qs = {norm(x) for x in NUMQ.findall(it["text"])}
        qnums.append((it, qs))

    allq = set().union(*[qs for _, qs in qnums])
    print(f"题面去重数字 {len(allq)} 个，扫 77k 页数 df…", flush=True)
    df = Counter()
    for s in pn:
        for x in allq & s:
            df[x] += 1

    # 分布
    vals = sorted(df.values())
    print(f"\n题面数字 df 分布（共 {len(vals)} 个）：")
    print(f"  df=1: {sum(1 for v in vals if v==1)}｜≤5: {sum(1 for v in vals if v<=5)}"
          f"｜≤20: {sum(1 for v in vals if v<=20)}｜≤100: {sum(1 for v in vals if v<=100)}"
          f"｜>1000: {sum(1 for v in vals if v>1000)}")
    print(f"  中位 {vals[len(vals)//2]}｜p90 {vals[int(.9*len(vals))]}｜最大 {vals[-1]}")

    years = [x for x in allq if re.fullmatch(r"(19|20)\d\d", x)]
    print(f"  其中年份（19xx/20xx）{len(years)} 个，df 中位 "
          f"{np.median([df[y] for y in years]) if years else 0:.0f}")

    # 每题：有选择性数字吗？只用这些反查，命中页是否覆盖金标
    hit_q = 0
    tot_q = 0
    page_cnt = []
    ok_cover = 0
    for it, qs in qnums:
        sel = [x for x in qs if 0 < df[x] <= THR]
        if not sel:
            continue
        tot_q += 1
        idx = set()
        for x in sel:
            idx |= {i for i, s in enumerate(pn) if x in s}
        page_cnt.append(len(idx))
        want = set()
        for r in it["references"]:
            want |= set(NUMR.findall(r if isinstance(r, str) else r.get("text", "")))
        if want and any(len(want & pnums[i]) / len(want) >= 0.6 for i in idx):
            ok_cover += 1
        hit_q += 1

    print(f"\n有低 df 数字（≤{THR}）的题：{tot_q}/{len(items)}")
    if page_cnt:
        print(f"  反查命中页数：中位 {int(np.median(page_cnt))}｜均值 {np.mean(page_cnt):.1f}｜最大 {max(page_cnt)}")
        print(f"  其中覆盖 ≥60% 金标数字的题：{ok_cover}/{tot_q}（{100*ok_cover/tot_q:.1f}%）")


if __name__ == "__main__":
    main()
