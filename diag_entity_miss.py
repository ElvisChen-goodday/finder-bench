"""实体命中/未命中时的检索表现（用已有的 mcnemar.jsonl 金标与名次，纯 CPU）。"""
import json

import entity as E

ents = E.Entity()
rows = [json.loads(l) for l in open("mcnemar.jsonl", encoding="utf-8")]
items = {json.loads(l)["qid"]: json.loads(l) for l in open("test_locked.jsonl", encoding="utf-8")}

hit_n = hit_hit = miss_n = miss_hit = 0
miss_q = []
for r in rows:
    q = items.get(r["qid"])
    if not q:
        continue
    h, how = ents.find(q["text"])
    ok = r["narr_rank"] <= 5
    if h:
        hit_n += 1
        hit_hit += ok
    else:
        miss_n += 1
        miss_hit += ok
        miss_q.append(q["text"])

n = hit_n + miss_n
print(f"总 {n}｜实体命中 {hit_n}（{100*hit_n/n:.1f}%）｜未命中 {miss_n}（{100*miss_n/n:.1f}%）")
print(f"命中组 R@5 {100*hit_hit/max(hit_n,1):5.1f}%")
if miss_n:
    print(f"未命中组 R@5 {100*miss_hit/miss_n:5.1f}%")
else:
    print("未命中组：本批没有（有金标页的题 100% 命中实体）")
print(f"\n未命中样本（前 12 条）：")
miss_all = [q["text"] for q in items.values() if not ents.find(q["text"])[0]]
print(f"574 题里实体未命中 {len(miss_all)} 条（{100*len(miss_all)/len(items):.1f}%）")
for t in miss_all[:12]:
    print("  -", t[:78])
