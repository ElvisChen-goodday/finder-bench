"""看 105 道数值题里被判 narrative 的那 29 道：置信度与题干特征。"""
import json
from collections import Counter

cache = json.loads(open("route_cache.json", encoding="utf-8").read())
items = [json.loads(l) for l in open("test_num.jsonl", encoding="utf-8")]

fn, tp = [], []
for it in items:
    c = cache.get(it["qid"])
    if not c or "raw" not in c:
        continue
    (tp if c["raw"] == "numeric" else fn).append((c, it["text"]))

print(f"判 numeric {len(tp)}｜判 narrative {len(fn)}")
print("FN 的置信度分布:", Counter(round(c["conf"], 1) for c, _ in fn).most_common())
print("TP 的置信度分布:", Counter(round(c["conf"], 1) for c, _ in tp).most_common())
print("\nFN 样例（含是否有数字/百分号/计数词）：")
for c, t in fn[:12]:
    flags = []
    if "%" in t:
        flags.append("%")
    if any(w in t.lower() for w in ("ratio", "margin", "per", "count", "headcount", "number",
                                    "how many", "rate", "growth", "trend")):
        flags.append("numword")
    print(f"  conf={c['conf']:.2f} [{c['how']}] {'/'.join(flags) or '-':10s} {t[:70]}")
