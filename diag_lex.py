"""词法路诊断：论述题靠术语定位，稀有词 AND 能不能把金标页捞进候选池。

做法：
  1) 题面取出内容词（len≥4、非停用词）
  2) 一遍扫 77k 页，只为题面词建倒排（算 df）
  3) 每题取"选择性词"（2≤df≤MAXDF），要求页内包含 ≥RATIO 的这些词 → 候选集
  4) 检查候选集里有没有覆盖 ≥60% 金标数字的页
"""
import json
import pickle
import re
import sys
from collections import defaultdict

NUMR = re.compile(r"-?\d[\d,]*\.?\d+")
WORD = re.compile(r"[A-Za-z][A-Za-z\-]{3,}")
STOP = set("""that this with from have has had been being were was are will would could should their there
than then them they these those into over under about above below after before during while where when
what which whose whom each other some such only also more most less least very much many both either
neither because since although though unless until whether within without across between among against
""".split())


def main(n=200, maxdf=500, ratio=0.6):
    items = [json.loads(l) for l in open("sampled_qual.jsonl", encoding="utf-8")][:n]
    pages = [json.loads(l) for l in open("pages.jsonl", encoding="utf-8")]
    pnums = pickle.loads(open("page_nums.pkl", "rb").read())

    qvocab = set()
    qterms = []
    for it in items:
        t = {w.lower() for w in WORD.findall(it["text"])} - STOP
        qterms.append((it, t))
        qvocab |= t
    print(f"题面词表 {len(qvocab)} 个，扫 {len(pages):,} 页建倒排…", flush=True)

    post = defaultdict(list)
    for i, p in enumerate(pages):
        words = {w.lower() for w in WORD.findall(p["text"][:20000])}
        for w in qvocab & words:
            post[w].append(i)
    print(f"倒排建成：{len(post)} 个词有 posting｜"
          f"posting 总量 {sum(len(v) for v in post.values()):,}", flush=True)

    tot = with_sel = cover = 0
    sizes = []
    for it, terms in qterms:
        want = set()
        for r in it["references"]:
            want |= set(NUMR.findall(r if isinstance(r, str) else r.get("text", "")))
        if not want:
            continue
        tot += 1
        sel = [t for t in terms if 2 <= len(post.get(t, [])) <= maxdf]
        if not sel:
            continue
        with_sel += 1
        cnt = defaultdict(int)
        for t in sel:
            for i in post[t]:
                cnt[i] += 1
        need = max(1, int(round(ratio * len(sel))))
        cand = [i for i, c in cnt.items() if c >= need]
        sizes.append(len(cand))
        if any(len(want & pnums[i]) / len(want) >= 0.6 for i in cand):
            cover += 1

    print(f"\nn={tot}｜有选择性词的题 {with_sel}（{100*with_sel/tot:.0f}%）")
    if sizes:
        sizes.sort()
        print(f"  候选集大小：中位 {sizes[len(sizes)//2]}｜p90 {sizes[int(.9*len(sizes))]}｜最大 {sizes[-1]}")
        print(f"  候选集里含金标覆盖页的题：{cover}/{with_sel}（{100*cover/with_sel:.1f}%）")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 200, int(a[1]) if len(a) > 1 else 500,
         float(a[2]) if len(a) > 2 else 0.6)
