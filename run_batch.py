"""两阶段批量管线：把 CE 跨题批处理，把 GPU 跑满；生成阶段只受 Qwen4 限速。

阶段 A（GPU）：所有题 → 候选池 → 跨题展开成 (query, page) 对 → 大批量 CE 打分 → 每题按 CE 分数取 top-5
阶段 B（网络）：逐题调 Qwen4 生成答案（26 rpm 下 4s/题是硬下限）

候选池（--pool，默认 auto）：
  auto   论述路=union（稠密 top-60 ∪ 实体域 BM25 top-60）
         数值路=dual（A15 双路：表路 稠密/BM25/行标签 RRF ＋ 文路 稠密/BM25 RRF，合并）
  union / dense / dual   强制两条泳道同用一种

排序（--rank，默认 ce）：
  ce   纯 CE 分数排序
  rrf  A15 原版：0.5/(60+粗排名次) + 0.5/(60+CE 名次)

中间结果落盘，可断点续跑：
  cand_{tag}.jsonl   每题候选与 CE top-5
  arm_{tag}.jsonl    最终答案（与旧管线格式一致，可直接接 ragas_batch.py）

用法：
  python run_batch.py --items test_locked.jsonl --n 574 --tag b574 --route text
  python run_batch.py --items test_num.jsonl --n 105 --tag b105 --route num
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

import q4
import route as R
import search as S
from eval_rerank import NEG
from run_rag_e2e import CE_BASE, CE_PATH, SHOT_NUM, SYS_NUM, SYS_TEXT  # noqa: F401

SYS_HYBRID = (
    "You are a financial analyst answering from a company's 10-K excerpt.\n"
    "Answer in at most 90 words. Use ONLY the provided context; if it does not contain the "
    "answer, say so plainly.\n"
    "If the question calls for a numeric value (an amount, percentage, ratio, difference, growth "
    "rate, or count): FIRST write one line of arithmetic using the exact figures from the context, "
    "THEN end your reply with a separate final line:\n"
    "ANSWER: <number>\n"
    "Give percentages as percent (12.77, not 0.1277). Nothing may follow that line. "
    "If no single numeric answer applies, answer in words and omit the ANSWER line.\n"
    "Never put the ANSWER line before the arithmetic line.")


JUDGE = {"yes": 9693, "no": 2152}

ANS_RE = re.compile(r"ANSWER:\s*\$?(-?[\d,]*\.?\d+)", re.I)
ANS_ANY = re.compile(r"ANSWER:\s*(NOT_FOUND|not found|n/?a|-?[\d,]*\.?\d+)", re.I)

JUDGE_SYS = ("You are a strict grader. You see a question and a model answer from a 10-K excerpt. "
             "Judge ONLY whether the answer is usable:\n"
             "- it must end with a line 'ANSWER: <number>' OR 'ANSWER: NOT_FOUND' "
             "(NOT_FOUND is valid and preferred when the excerpt truly lacks the figures);\n"
             "- if a number is given, it must match the arithmetic shown and state the scale.\n"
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
        # Fail closed, not open: an unparseable verdict must not be recorded as PASS.
        return {"verdict": "FIX", "problems": ["judge_unparsed"], "note": "unparsed"}
    try:
        d = json.loads(out[i:j + 1])
    except Exception:
        return {"verdict": "FIX", "problems": ["judge_unparsed"], "note": "unparsed"}
    if str(d.get("verdict", "")).upper() not in ("PASS", "FIX"):
        d["verdict"] = "FIX"
        d.setdefault("problems", []).append("judge_unparsed")
    return d


def load_ce_local(path, base=None):
    from eval_rerank import load_ce
    return load_ce(path, base)


def ce_pairs(tok, mdl, pairs, max_len=1024, batch=48):
    """pairs: [(query, doc)] → 每对的 yes−no logit 差。

    必须与 eval_rerank.ce_scores 完全同模板/同取位置，否则排序就是噪声：
      · 用 Qwen3-Reranker 的 chat 模板（TPL/INS），add_special_tokens=False
      · 取 attention_mask 最后一个真实 token 的 hidden state，而不是 logits[:, -1]
      · 原始 logit 差（不 sigmoid）
    """
    from eval_rerank import INS, NO, TPL, YES
    import torch
    flat = []
    for i, (q, t) in enumerate(pairs):
        parts = [t] if len(t) <= 3200 else [t[:len(t) // 2], t[len(t) // 2:]]
        for ch in parts:
            flat.append((i, q, ch[:3200]))
    out = {}
    with torch.no_grad():
        for s in range(0, len(flat), batch):
            ch = flat[s:s + batch]
            enc = tok([TPL.format(ins=INS, q=q, d=d) for _, q, d in ch],
                      return_tensors="pt", padding=True, truncation=True,
                      max_length=max_len, add_special_tokens=False).to("cuda")
            hs = mdl.model(**enc).last_hidden_state
            idx = enc["attention_mask"].sum(1) - 1
            lg = mdl.lm_head(hs[torch.arange(len(ch)), idx])
            v = (lg[:, YES] - lg[:, NO]).float().cpu().tolist()
            for (i, _, _), x in zip(ch, v):
                out[i] = max(out.get(i, -9e9), float(x))
    return [out[i] for i in range(len(pairs))]


def load_done(cpath, items):
    """Resume bookkeeping: only rows that finished phase A (they carry `top`) count.

    Phase A appends candidates first and rewrites the file with `top` only after the
    CE pass. A run killed in between leaves rows without `top`; counting those as done
    makes the next run skip phase A and die in phase B with KeyError: 'top'. So drop
    them and let phase A redo those questions.
    """
    if not cpath.exists():
        return set()
    rows, all_rows = [], 0
    with cpath.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            all_rows += 1
            r = json.loads(line)
            if "top" in r and r.get("qid"):
                rows.append(r)
    if len(rows) != all_rows:
        with cpath.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[A] 丢弃 {all_rows - len(rows)} 条只写了候选、没有 top 的半成品行", flush=True)
    return {r["qid"] for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="test_locked.jsonl")
    ap.add_argument("--n", type=int, default=574)
    ap.add_argument("--tag", default="b")
    ap.add_argument("--route", default="text", choices=["auto", "text", "num"])
    ap.add_argument("--cand", type=int, default=60)
    ap.add_argument("--pool", default="auto", choices=["auto", "union", "dense", "dual"])
    ap.add_argument("--rank", default="ce", choices=["ce", "rrf"])
    ap.add_argument("--ce-batch", type=int, default=48)
    ap.add_argument("--gen-workers", type=int, default=3)
    ap.add_argument("--phase", default="all", choices=["all", "A", "B"])
    ap.add_argument("--conf-thr", type=float, default=0.7)
    ap.add_argument("--judge", dest="judge", action="store_true", default=True)
    ap.add_argument("--no-judge", dest="judge", action="store_false")
    ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--judge-mode", default="format", choices=["a15", "format"],
                    help="format (default, and what the reported run used): stop at the first "
                         "well-formed ANSWER line, so the judge only catches unparseable answers. "
                         "a15: a FIX verdict re-solves even when an ANSWER line exists — measured "
                         "on 105 numeric questions it fires 47 extra re-solves and changes accuracy "
                         "by nothing (p=0.51), so it is off by default to save the calls.")
    ap.add_argument("--dual-ce", dest="dual_ce", action="store_true", default=True)
    ap.add_argument("--no-dual-ce", dest="dual_ce", action="store_false")
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.items, encoding="utf-8")][: a.n]
    cpath = Path(f"cand_{a.tag}.jsonl")
    cdone = load_done(cpath, items)

    # ── 阶段 A ──
    if a.phase in ("all", "A") and len(cdone) < len(items):
        import torch
        from pilot_a15 import bm25, norm_query
        print(f"[A] 检索 + CE 批量打分（已完成 {len(cdone)}）", flush=True)
        d = S.load()
        S.encoder()
        meta, pages, V = d["meta"], d["pages"], d["vecs"]
        import entity as E
        ents = E.Entity()
        tick = {}
        for i, m in enumerate(meta):
            tick.setdefault(m["ticker"], []).append(i)
        tick = {t: np.array(v, dtype=np.int32) for t, v in tick.items()}
        bad = np.array([bool(NEG.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                        for p in pages])
        DP = None
        if a.pool in ("dual", "auto"):
            from dualpath import DualPath
            DP = DualPath()
            print("[pool] 数值路 = A15 双路（表路 RRF ∪ 文路 RRF）", flush=True)

        def pool_of(rt):
            if a.pool != "auto":
                return a.pool
            return "dual" if rt == "numeric" else "union"

        todo = [it for it in items if it["qid"] not in cdone]
        t0 = time.time()
        with cpath.open("a", encoding="utf-8") as f:
            for k, it in enumerate(todo, 1):
                q = it["text"]
                if a.route == "text":
                    rt, conf = "narrative", 1.0
                elif a.route == "num":
                    rt, conf = "numeric", 1.0
                else:
                    rt, _raw, conf, _how = R.route(it["qid"], q, conf_thr=a.conf_thr)
                qv = S.embed([q])[0]
                sc = V.astype(np.float32) @ qv
                hit, _ = ents.find(q)
                hit = [t for t in hit if t in tick]
                if hit:
                    sc[np.concatenate([tick[t] for t in hit])] += 0.15
                sc[bad] -= 0.10
                pf = pool_of(rt)
                if pf == "dual" and rt == "numeric":
                    cand = DP.dual(q, hit, sc)          # A15：表路 RRF ∪ 文路 RRF
                elif pf == "dense":
                    cand = [int(i) for i in np.argsort(-sc)[: a.cand]]
                else:                                    # union：稠密 ∪ 实体域 BM25
                    cand = [int(i) for i in np.argsort(-sc)[: a.cand]]
                    pool = [int(i) for t in hit for i in tick[t]] if hit \
                        else [int(i) for i in np.argsort(-sc)[:200]]
                    if len(pool) > 400:                  # 多实体误匹配时池子会爆，截断避免 BM25 卡死
                        pool = [pool[j] for j in np.argsort(-sc[pool])[:400]]
                    b = bm25(norm_query(q), {p: pages[p]["text"] for p in pool}, pool)
                    bm = [pool[j] for j in np.argsort(-b)[: a.cand]]
                    cand = list(dict.fromkeys(cand + bm))
                f.write(json.dumps({"qid": it["qid"], "rt": rt, "conf": conf,
                                    "pool": pf, "cand": cand},
                                   ensure_ascii=False) + "\n")
                if k % 25 == 0:
                    el = time.time() - t0
                    print(f"  [A] {k}/{len(todo)}｜{el/k:.2f}s/题｜eta {(len(todo)-k)*el/k/60:.0f} min",
                          flush=True)

        # CE 跨题批量
        rows = [json.loads(l) for l in cpath.open(encoding="utf-8")]
        qtext = {it["qid"]: it["text"] for it in items}
        grp = {"narrative": ([], []), "numeric": ([], [])}
        for r in rows:
            key = "numeric" if (a.dual_ce and r.get("rt") == "numeric") else "narrative"
            pr, ow = grp[key]
            for p in r["cand"]:
                pr.append((qtext[r["qid"]], pages[p]["text"]))
                ow.append((r["qid"], p))
        scores = {}
        t0 = time.time()
        for key, (pr, ow) in grp.items():
            if not pr:
                continue
            if key == "numeric":
                tk, md = load_ce_local(CE_PATH["number"], None)
            else:
                tk, md = load_ce_local(CE_PATH["narrative"], CE_BASE)   # 按需加载，避免两模型同时常驻
            print(f"[A] CE[{key}] {len(pr)} 对", flush=True)
            CH = 4000
            for s in range(0, len(pr), CH):
                sc = ce_pairs(tk, md, pr[s:s + CH], batch=a.ce_batch)
                for (qid, p), v in zip(ow[s:s + CH], sc):
                    scores.setdefault(qid, {})[p] = v
                print(f"  [A] CE[{key}] {min(s+CH, len(pr))}/{len(pr)}｜{(time.time()-t0):.0f}s", flush=True)
            del tk, md
            torch.cuda.empty_cache()
        with cpath.open("w", encoding="utf-8") as f:
            for r in rows:
                sc = scores[r["qid"]]
                if a.rank == "rrf":            # A15 原版：粗排名次与 CE 名次各占一半
                    coarse = {p: i for i, p in enumerate(r["cand"])}
                    order_ce = sorted(r["cand"], key=lambda p: -sc.get(p, 0))
                    ce_rank = {p: i for i, p in enumerate(order_ce)}
                    fused = {p: 0.5 / (60 + coarse[p]) + 0.5 / (60 + ce_rank[p])
                             for p in r["cand"]}
                    top = sorted(fused, key=lambda p: -fused[p])[:5]
                else:                          # 默认纯 CE
                    top = sorted(r["cand"], key=lambda p: -sc.get(p, 0))[:5]
                r["top"] = top
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("[A] 完成", flush=True)

    # ── 阶段 B ──
    if a.phase in ("all", "B"):
        from concurrent.futures import ThreadPoolExecutor
        if not cpath.exists():
            raise SystemExit(f"{cpath} 不存在：阶段 B 需要先跑完阶段 A"
                             f"（去掉 --phase B 或先运行 --phase A）")
        rows = {json.loads(l)["qid"]: json.loads(l) for l in cpath.open(encoding="utf-8")}
        pages = [json.loads(l) for l in open("pages.jsonl", encoding="utf-8")]
        meta = [json.loads(l) for l in open("meta.jsonl", encoding="utf-8")]
        out = Path(f"arm_{a.tag}.jsonl")
        done = {json.loads(l)["qid"] for l in out.open(encoding="utf-8")} if out.exists() else set()
        todo = [it for it in items if it["qid"] not in done]
        print(f"[B] 生成 {len(todo)}（已完成 {len(done)}）", flush=True)

        def ask(it):
            r = rows[it["qid"]]
            ctxs = [pages[p]["text"] for p in r["top"]]
            body = "\n\n---\n\n".join(f"[page {i+1}]\n{c}" for i, c in enumerate(ctxs))
            if r["rt"] == "numeric":                     # A15 数值契约（含示例），尾行 ANSWER
                msgs = [{"role": "system", "content": SYS_NUM},
                        {"role": "user",
                         "content": f"{SHOT_NUM}\n\n--- Document ---\n{body}\n\nQuestion: {it['text']}"}]
                cap = 512
            else:                                        # 论述契约
                msgs = [{"role": "system", "content": SYS_TEXT},
                        {"role": "user", "content": f"CONTEXT:\n{body}\n\nQUESTION: {it['text']}"}]
                cap = 600
            ans, usage = q4.chat(msgs, max_tokens=cap)
            jd, rounds, hist = None, 0, []
            if a.judge and r["rt"] == "numeric":          # A15 两态判官 + 重解
                while True:
                    jd = judge(it["text"], ans)
                    verdict = str(jd.get("verdict", "")).upper()
                    hist.append(verdict)
                    # A15 semantics: only PASS ends the loop. A FIX with a well-formed
                    # ANSWER line still means "arithmetic/unit/calculation problem".
                    # --judge-mode format restores the older behaviour that stopped as soon
                    # as an ANSWER line existed (a judge that can only catch unparseable
                    # answers); kept so both settings are reproducible.
                    if verdict == "PASS" or (a.judge_mode == "format" and ANS_ANY.search(ans or "")):
                        break
                    if rounds >= a.max_rounds:
                        break
                    rounds += 1
                    probs = ", ".join(jd.get("problems") or ["unspecified"])
                    fb = ("Your previous answer was rejected by the grader. Problems: "
                          f"{probs}. Reply again: first one line of arithmetic using the exact "
                          "figures from the context, then a separate FINAL line "
                          "'ANSWER: <number>'. If the context truly lacks the figures, end with "
                          "'ANSWER: NOT_FOUND' instead of guessing.")
                    ans, usage = q4.chat(msgs + [{"role": "assistant", "content": ans},
                                                 {"role": "user", "content": fb}], max_tokens=cap)
            return {"qid": it["qid"], "category": it["category"], "question": it["text"],
                    "route": r["rt"], "conf": r.get("conf"), "pool": r.get("pool"),
                    "how": "batch", "judge": jd, "judge_verdicts": hist, "judge_mode": a.judge_mode,
                    "rounds": rounds,
                    "doc_ids": [meta[p]["doc_id"] for p in r["top"]],
                    "contexts": ctxs, "answer": ans, "usage": usage}

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=a.gen_workers) as pool, out.open("a", encoding="utf-8") as f:
            futs = []
            for k, it in enumerate(todo, 1):
                futs.append(pool.submit(ask, it))
                if len(futs) >= a.gen_workers * 2:
                    f.write(json.dumps(futs.pop(0).result(), ensure_ascii=False) + "\n")
                    f.flush()
                if k % 25 == 0:
                    el = time.time() - t0
                    print(f"  [B] {k}/{len(todo)}｜{el/k:.2f}s/题｜eta {(len(todo)-k)*el/k/60:.0f} min",
                          flush=True)
            for fu in futs:
                f.write(json.dumps(fu.result(), ensure_ascii=False) + "\n")
        print(f"[B] 完成 → {out}｜{(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
