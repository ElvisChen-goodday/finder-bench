"""检查反向误判：105 道数值题（金标全为 numeric）在 auto 路由下会被判成什么。"""
import json

import route as R

items = [json.loads(l) for l in open("test_num.jsonl", encoding="utf-8")]
tp = fn = 0
fn_list = []
for i, it in enumerate(items, 1):
    rt, how = R.route(it["qid"], it["text"])
    if rt == "numeric":
        tp += 1
    else:
        fn += 1
        fn_list.append((it["text"], how))
    if i % 25 == 0:
        print(f"  {i}/{len(items)}", flush=True)

n = len(items)
print(f"\n数值题 {n}｜判对 {tp}（{100*tp/n:.1f}%）｜漏判成 narrative {fn}（{100*fn/n:.1f}%）")
print("\n漏判样本：")
for t, how in fn_list:
    print(f"  - [{how}] {t[:80]}")
