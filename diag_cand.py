"""候选池诊断：金标证据在 top-N 里能不能被"够到"。

口径复用 eval_content.py：单页覆盖 ≥60% 金标参考数字算命中（不做 id 对齐）。
对比三档：
  global  全库稠密 top-N
  entity  只在识别出的目标报告内取 top-N（实体命中时）
  oracle  全库任意页能否覆盖（理论上限）
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

NUM = re.compile(r"-?\d[\d,]*\.?\d+")
NS = [5, 20, 60, 200]


def main(n=200, thr=0.6):
    import entity as E
    import search as S

    d = S.load()
    meta, pages, V = d["meta"], d["pages"], d["vecs"]
    cache = Path("page_nums.pkl")
    if cache.exists():
        import pickle
        nums = pickle.loads(cache.read_bytes())
    else:
        nums = [set(NUM.findall(p["text"])) for p in pages]
        import pickle
        cache.write_bytes(pickle.dumps(nums))
        print(f"数字索引已建：{len(nums):,} 页", flush=True)

    ents = E.Entity()
    tick = {}
    for i, m in enumerate(meta):
        tick.setdefault(m["ticker"], []).append(i)
    tick = {t: np.array(v, dtype=np.int32) for t, v in tick.items()}

    items = [json.loads(l) for l in open("sampled_qual.jsonl", encoding="utf-8")][:n]
    gold = {x["qid"]: x for x in items}
    rows = [json.loads(l) for l in open("arm_ret.jsonl", encoding="utf-8")][:n]

    stat = {("global", k): 0 for k in NS}
    stat.update({("entity", k): 0 for k in NS})
    oracle = 0
    ent_found = 0
    tot = 0

    for r in rows:
        q = r["question"]
        want = set()
        for x in gold[r["qid"]]["references"]:
            want |= set(NUM.findall(x if isinstance(x, str) else x.get("text", "")))
        if not want:
            continue
        tot += 1
        qv = S.embed([q])[0]
        sc = (V.astype(np.float32) @ qv)

        def cov(i):
            return len(want & nums[i]) / len(want)

        order = np.argsort(-sc)
        for k in NS:
            if any(cov(int(i)) >= thr for i in order[:k]):
                stat[("global", k)] += 1

        hit, _ = ents.find(q)
        hit = [t for t in hit if t in tick]
        if hit:
            ent_found += 1
            idx = np.concatenate([tick[t] for t in hit])
            sub = sc[idx]
            sub_order = idx[np.argsort(-sub)]
            for k in NS:
                if any(cov(int(i)) >= thr for i in sub_order[:k]):
                    stat[("entity", k)] += 1

        if any(cov(i) >= thr for i in range(len(nums))):
            oracle += 1

    print(f"n={tot}｜实体命中 {ent_found}｜oracle（全库有可覆盖页）{oracle}")
    print(f"\n{'候选池':10s}{'global':>10s}{'entity限定':>12s}")
    for k in NS:
        g = stat[("global", k)]
        e = stat[("entity", k)]
        print(f"top-{k:<6d}{100*g/tot:9.1f}%{100*e/max(ent_found,1):11.1f}%  (分母 {tot}/{ent_found})")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200,
         float(sys.argv[2]) if len(sys.argv) > 2 else 0.6)
