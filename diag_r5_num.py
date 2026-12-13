"""诊断：数值题 R@5 只有 47% 卡在哪一环（候选池 vs 重排）。"""
import json
import pickle
import re

import numpy as np

import entity as E
import search as S

NUMR = re.compile(r"-?[\d,]*\.?\d+")
d = S.load()
S.encoder()
meta, pages, V = d["meta"], d["pages"], d["vecs"]
pnums = [set(x.replace(",", "") for x in s)
         for s in pickle.loads(open("page_nums.pkl", "rb").read())]
ents = E.Entity()
tick = {}
for i, m in enumerate(meta):
    tick.setdefault(m["ticker"], []).append(i)
NEGP = re.compile(r"exhibit\s+index|table\s+of\s+contents|^\s*signatures\s*$", re.I | re.M)
bad = np.array([bool(NEGP.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                for p in pages])

items = {json.loads(l)["qid"]: json.loads(l) for l in open("test_num.jsonl", encoding="utf-8")}
arm = {json.loads(l)["qid"]: json.loads(l) for l in open("arm_numnarr.jsonl", encoding="utf-8")}

stats = {"n": 0, "d60": 0, "d200": 0, "ent_hit": 0, "ent_ok": 0, "top5": 0}
ranks = []
for q, it in items.items():
    want = set()
    for x in it.get("references", []):
        want |= set(y.replace(",", "") for y in NUMR.findall(x if isinstance(x, str) else ""))
    if not want:
        continue
    cov = {i: len(want & pn) / len(want) for i, pn in enumerate(pnums)}
    best = max(cov.values())
    if best < 0.6:
        continue
    gs = [i for i, c in cov.items() if c == best]
    if len(gs) != 1:
        continue
    gold = gs[0]
    stats["n"] += 1
    qv = S.embed([it["text"]])[0]
    sc = V.astype(np.float32) @ qv
    hit, _ = ents.find(it["text"])
    hit = [t for t in hit if t in tick]
    stats["ent_hit"] += bool(hit)
    if hit:
        sc[np.concatenate([tick[t] for t in hit])] += 0.15
        idx = [i for t in hit for i in tick[t]]
        if gold in idx:
            stats["ent_ok"] += 1
    sc[bad] -= 0.10
    order = np.argsort(-sc)
    r = int(np.where(order == gold)[0][0]) + 1
    ranks.append(r)
    stats["d60"] += r <= 60
    stats["d200"] += r <= 200
    gd = meta[gold]["doc_id"]
    stats["top5"] += gd in arm[q]["doc_ids"]

n = stats["n"]
print(f"有金标页 {n}")
print(f"  实体命中            {100*stats['ent_hit']/n:5.1f}%")
print(f"  实体命中且金标在报告内 {100*stats['ent_ok']/n:5.1f}%")
print(f"  金标在稠密 top-60    {100*stats['d60']/n:5.1f}%   ← 候选池上限")
print(f"  金标在稠密 top-200   {100*stats['d200']/n:5.1f}%")
print(f"  最终 top-5 命中      {100*stats['top5']/n:5.1f}%")
ranks = np.array(ranks)
print(f"\n稠密排名分位：p25 {np.percentile(ranks,25):.0f}｜中位 {np.median(ranks):.0f}"
      f"｜p75 {np.percentile(ranks,75):.0f}｜max {ranks.max()}")
