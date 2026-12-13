"""用 A15 的完整方法跑 FinDER 数值题：双路召回 → CE(number) → ANSWER 契约 → 两态判官 → 重解。

与 A15 一致的部分：
  · 检索：表格路(含表mask + 稠密/BM25/行标签 RRF) top-30 ∪ 正文路(稠密/BM25 RRF) top-30 → CE(α=0.5) → top-5
  · 生成：SYS + SHOT + Document + Question，要求最后一行 `ANSWER: <number>`，max_tokens 512
  · 判官：只看答案（不看页），判 PASS / FIX，FIX 时给问题标签
  · 重解：同一批页 + 判官反馈，最多 2 轮（不换检索）

用法：python run_a15_numeric.py [--n 105] [--rounds 2]
输出：arm_a15num.jsonl
"""
import argparse
import json
import re
import time

import numpy as np
import pyarrow.parquet as pq

import q4
from pilot_a15 import TRE, STOP, bm25, norm_query
from pilot_a15 import TOPK

NEGP = re.compile(r"exhibit\s+index|table\s+of\s+contents|^\s*signatures\s*$", re.I | re.M)

SYS = ("You are a financial analyst. You are given pages from a company's annual report (10-K) in "
       "markdown. Answer the question with a single numeric answer. If the question asks for a "
       "percentage, answer in percent (e.g. 12.77 not 0.1277). Be brief: at most one short "
       "calculation, then the final line: ANSWER: <number>")
SHOT = ("Q: A company reported net sales of $1,200 million in 2023 and $1,000 million in 2022. "
        "What was the percentage increase in net sales?\n"
        "A: (1200 - 1000) / 1000 * 100 = 20.0\nANSWER: 20.0")
NUMTXT = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
ANS_RE = re.compile(r"ANSWER\s*:\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", re.I)

JUDGE_SYS = ("You are a strict grader. You see a question and a model answer. Judge ONLY whether "
             "the answer is usable: it must end with 'ANSWER: <number>', the number must be "
             "consistent with the arithmetic shown, and units/scale must be stated. "
             'Output ONLY JSON: {"verdict":"PASS|FIX","problems":["no_answer_line"|'
             '"no_number"|"arithmetic_mismatch"|"missing_unit"|"no_calculation"],"note":"..."}')


def parse_ans(text):
    m = ANS_RE.search(text or "")
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except Exception:
        return None


def judge(q, ans):
    p = (f"QUESTION: {q}\n\nMODEL ANSWER:\n{(ans or '')[:2000]}\n\n"
         "Decide PASS or FIX and list problems.")
    out, _ = q4.chat([{"role": "system", "content": JUDGE_SYS},
                      {"role": "user", "content": p}], max_tokens=300)
    i, j = out.find("{"), out.rfind("}")
    if i < 0 or j <= i:
        return {"verdict": "PASS", "problems": [], "note": "unparsed"}
    try:
        return json.loads(out[i:j + 1])
    except Exception:
        return {"verdict": "PASS", "problems": [], "note": "unparsed"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=105)
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()

    import entity as E
    import search as S
    import torch
    from eval_rerank import ce_scores, load_ce

    rows = pq.ParquetFile("finder.parquet").read().to_pylist()
    hold = set(json.load(open("label_report.json", encoding="utf-8"))["holdout_tickers"])
    ents = E.Entity()
    num = [r for r in rows if (r.get("type") or "None") != "None"
           and (ents.find(r["text"])[0] & hold)][: a.n]
    print(f"数值题 {len(num)}", flush=True)

    d = S.load()
    S.encoder()
    meta, pages, V = d["meta"], d["pages"], d["vecs"]
    rowlab = {}
    for line in open("rowlabels.jsonl", encoding="utf-8"):
        r = json.loads(line)
        rowlab[r["doc_id"]] = r["labels"]
    tick = {}
    for i, m in enumerate(meta):
        tick.setdefault(m["ticker"], []).append(i)
    tick = {t: np.array(v, dtype=np.int32) for t, v in tick.items()}
    has_tbl = np.array([p["n_tables"] > 0 for p in pages])
    bad = np.array([bool(NEGP.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                    for p in pages])
    ce = load_ce("D:/RAG/table_qa/models/qwen3_reranker_number", None)
    print("[CE] number loaded", flush=True)

    out = open("arm_a15num.jsonl", "w", encoding="utf-8")
    t0, rounds_used = time.time(), {0: 0, 1: 0, 2: 0}

    for k, r in enumerate(num, 1):
        q = r["text"]
        qv = S.embed([q])[0]
        sc = V.astype(np.float32) @ qv
        hit, _ = ents.find(q)
        hit = [t for t in hit if t in tick]
        if hit:
            sc[np.concatenate([tick[t] for t in hit])] += 0.15
        sc[bad] -= 0.10

        pl = [int(i) for t in hit for i in tick[t]] or [int(i) for i in np.argsort(-sc)[:200]]
        b = bm25(norm_query(q), {p: pages[p]["text"] for p in pl}, pl)
        mask = np.array([has_tbl[p] for p in pl])
        s_sub = sc[pl]
        qts = set(t for t in TRE.findall(norm_query(q)) if t not in STOP and len(t) > 1)
        rowlex = {}
        for p in pl:
            best_r = 0.0
            for lab in rowlab.get(meta[p]["doc_id"], []):
                lt = set(TRE.findall(lab.lower()))
                if lt and qts:
                    best_r = max(best_r, len(lt & qts) / len(qts))
            rowlex[p] = best_r
        import collections
        ts = collections.defaultdict(float)
        for arr in (s_sub, b):
            for rr, j in enumerate(np.argsort(-np.where(mask, arr, -1e9))):
                ts[pl[j]] += 1.0 / (60 + rr)
        for rr, p in enumerate(sorted(rowlex, key=lambda x: -rowlex[x])):
            ts[p] += 1.0 / (60 + rr)
        table_path = [p for p, _ in sorted(ts.items(), key=lambda x: -x[1])][:TOPK]
        xs = collections.defaultdict(float)
        for arr in (s_sub, b):
            for rr, j in enumerate(np.argsort(-arr)):
                xs[pl[j]] += 1.0 / (60 + rr)
        text_path = [p for p, _ in sorted(xs.items(), key=lambda x: -x[1])][:TOPK]
        cand = sorted(set(table_path) | set(text_path),
                      key=lambda p: -(ts.get(p, 0) + xs.get(p, 0)))
        cs = ce_scores(torch, *ce, q, [pages[i]["text"] for i in cand])
        cs = {cand[i]: v for i, v in cs.items()}
        coarse = {p: rr for rr, p in enumerate(cand)}
        cr = {p: rr for rr, (p, _) in enumerate(sorted(cs.items(), key=lambda x: -x[1]))}
        fused = {p: 0.5 / (60 + coarse[p]) + 0.5 / (60 + cr[p]) for p in cs}
        top5 = sorted(fused.items(), key=lambda x: -x[1])[:5]
        top5 = [p for p, _ in top5]

        body = "\n".join(f"[page {i+1}]\n{pages[p]['text']}" for i, p in enumerate(top5))
        user = f"{SHOT}\n\n--- Document ---\n{body}\n\nQuestion: {q}"
        ans, usage = q4.chat([{"role": "system", "content": SYS},
                              {"role": "user", "content": user}], max_tokens=512)
        rounds, jd = 0, None
        while rounds < a.rounds:
            jd = judge(q, ans)
            if jd.get("verdict", "PASS").upper() == "PASS" or parse_ans(ans) is not None:
                break
            rounds += 1
            fb = ("Your previous answer had problems: " + ", ".join(jd.get("problems", [])) +
                  ".\nRecompute: quote the exact row label and the two period values from the "
                  "pages above, show the arithmetic, and end with ANSWER: <number>.")
            ans2, usage = q4.chat([{"role": "system", "content": SYS},
                                   {"role": "user", "content": user + "\n\n" + fb}],
                                  max_tokens=512)
            if not ans2:
                break
            ans = ans2
        rounds_used[rounds] = rounds_used.get(rounds, 0) + 1
        out.write(json.dumps({"qid": r["_id"], "type": r.get("type"), "question": q,
                              "doc_ids": [meta[p]["doc_id"] for p in top5],
                              "answer": ans, "number": parse_ans(ans),
                              "judge": jd, "rounds": rounds},
                             ensure_ascii=False) + "\n")
        out.flush()
        if k % 15 == 0:
            el = time.time() - t0
            ok = sum(1 for _ in open("arm_a15num.jsonl", encoding="utf-8"))
            print(f"  {k}/{len(num)}｜{el/k:.1f}s/题｜eta {(len(num)-k)*el/k/60:.0f} min"
                  f"｜有 ANSWER 的比例待统计", flush=True)
    out.close()
    print(f"完成：{len(num)} 题，{(time.time()-t0)/60:.1f} 分钟｜重解轮次分布 {rounds_used}")


if __name__ == "__main__":
    main()
