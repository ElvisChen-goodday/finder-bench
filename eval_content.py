"""内容命中体检（不做 id 对齐）：参考里的数字/关键词能否在 top-k 页里找到。

两个口径：
  single : top-1 页单独就要覆盖 ≥thr 的参考数字（严）
  union  : top-k 页合起来覆盖 ≥thr（衡量"证据是否可达"，用于生成）
"""
import json
import re
import sys

import numpy as np

NUM = re.compile(r"-?\d[\d,]*\.?\d+")


def nz(s):
    return re.sub(r"\s+", " ", s or "").strip()


def main(n=100, k=5, thr=0.6):
    import pyarrow.parquet as pq
    import search as S

    d = S.load()
    rows = pq.ParquetFile("finder.parquet").read().to_pylist()[:n]
    single = {1: 0, 3: 0, 5: 0}
    union = {1: 0, 3: 0, 5: 0}
    word_hit = {5: 0}
    tot = 0

    for r in rows:
        q = r["text"]
        refs = r["references"] or []
        want = set()
        for x in refs:
            want |= set(NUM.findall(x if isinstance(x, str) else x.get("text", "")))
        top = S.search(q, k=k)
        tot += 1
        if not want:
            continue

        page_cov = []
        acc_by_k = {}
        acc = set()
        for rank, (m, _) in enumerate(top, 1):
            txt = d["pages"][m["i"]]["text"]
            got = set(NUM.findall(txt))
            page_cov.append(len(want & got) / len(want))
            acc |= got
            acc_by_k[rank] = len(want & acc) / len(want)
        for K in (1, 3, 5):
            K = min(K, len(page_cov))
            if any(c >= thr for c in page_cov[:K]):
                single[K] += 1
            if acc_by_k.get(K, 0) >= thr:
                union[K] += 1
        # 词面参考：参考里最长的 12 个词是否出现在 top-5 某页
        ref_txt = " ".join(x if isinstance(x, str) else x.get("text", "") for x in refs)
        toks = [w for w in re.findall(r"[A-Za-z]{6,}", nz(ref_txt))][:40]
        if toks:
            hits = sum(1 for m, _ in top[:5]
                       if sum(t.lower() in d["pages"][m["i"]]["text"].lower() for t in toks) >= len(toks) * 0.7)
            word_hit[5] += hits > 0

    print(f"n={tot}｜thr={thr:.0%} 参考数字覆盖｜k=5")
    print(f"  single（单页即可覆盖）: hit@1 {100*single[1]/tot:.1f}%｜hit@3 {100*single[3]/tot:.1f}%｜hit@5 {100*single[5]/tot:.1f}%")
    print(f"  union （top-k 合并覆盖）: hit@1 {100*union[1]/tot:.1f}%｜hit@3 {100*union[3]/tot:.1f}%｜hit@5 {100*union[5]/tot:.1f}%")
    print(f"  词面（参考长词 ≥70% 出现在某页）: hit@5 {100*word_hit[5]/tot:.1f}%")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 100, int(a[1]) if len(a) > 1 else 5,
         float(a[2]) if len(a) > 2 else 0.6)
