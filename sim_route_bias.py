"""离线模拟路由偏置策略：用 route_cache 里已有的 LLM 判定，比较不同阈值下的 FN/FP。"""
import json

cache = json.loads(open("route_cache.json", encoding="utf-8").read())
items = [json.loads(l) for l in open("test_num.jsonl", encoding="utf-8")]
txt = [json.loads(l) for l in open("test_locked.jsonl", encoding="utf-8")]

POLICIES = {
    "现行 (num≥0.7)": dict(num=0.7, nar=0.0),
    "偏置A (num≥0.4)": dict(num=0.4, nar=0.0),
    "偏置B (num≥0.4, nar<0.55→numeric)": dict(num=0.4, nar=0.55),
    "偏置C (全判 numeric)": dict(num=0.0, nar=1.0),
}


def decide(c, num_thr, nar_thr):
    raw, conf = c["raw"], c.get("conf", 0.6)
    if raw == "numeric":
        return "numeric" if conf >= num_thr else "narrative"
    return "numeric" if conf < nar_thr else "narrative"


def stats(rows, want, name, num_thr, nar_thr):
    n = hit = 0
    for it in rows:
        c = cache.get(it["qid"])
        if not c:
            continue
        n += 1
        hit += decide(c, num_thr, nar_thr) == want
    return hit, n


print("=== 数值题 105（金标全 numeric；hit = 判成 numeric 的比例＝召回）===")
for name, p in POLICIES.items():
    h, n = stats(items, "numeric", name, p["num"], p["nar"])
    print(f"{name:34s} 召回 {100*h/n:5.1f}%  ({h}/{n})")

print("\n=== 论述题 574（金标全 narrative；hit = 判成 narrative 的比例＝特异度）===")
for name, p in POLICIES.items():
    h, n = stats(txt, "narrative", name, p["num"], p["nar"])
    print(f"{name:34s} 特异度 {100*h/n:5.1f}%  ({h}/{n})  误判成数值 {n-h}")
