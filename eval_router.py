"""路由准确率评估：用数据集自带的 type 字段当标注（只用于评估，不参与推理）。"""
import json
import random

import pyarrow.parquet as pq

import entity as E
import route as R


def main(n=100):
    hold = set(json.load(open("results/label_report.json", encoding="utf-8"))["holdout_tickers"])
    ents = E.Entity()
    num, nar = [], []
    for r in pq.ParquetFile("finder.parquet").read().to_pylist():
        if not (ents.find(r["text"])[0] & hold):
            continue
        (num if (r.get("type") or "None") != "None" else nar).append(r)
    rng = random.Random(7)
    rng.shuffle(num); rng.shuffle(nar)
    sample = num[: n // 2] + nar[: n // 2]
    print(f"标注：numeric {len(num)} / narrative {len(nar)}｜抽 {len(sample)}", flush=True)

    tp = fp = fn = tn = 0
    how = {}
    for i, r in enumerate(sample, 1):
        rt, _raw, _conf, h = R.route(r["_id"], r["text"])
        how[h] = how.get(h, 0) + 1
        gold = (r.get("type") or "None") != "None"
        pred = rt == "numeric"
        tp += pred and gold
        fp += pred and not gold
        fn += (not pred) and gold
        tn += (not pred) and not gold
        if pred != gold:
            print(f"  ✗ 标{'数值' if gold else '论述'}→判{rt} [{h}] {r['text'][:70]}", flush=True)
    p = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    acc = (tp + tn) / len(sample)
    print(f"\n路由：accuracy {100*acc:.1f}%｜precision {100*p:.1f}%｜recall {100*rc:.1f}%")
    print(f"混淆：TP{tp} FP{fp} FN{fn} TN{tn}")
    print(f"判定依据分布：{how}")


if __name__ == "__main__":
    main()
