"""Arm3：稠密 top-N → Qwen3-Reranker-0.6B 精排 → RRF(α=0.5) → top-5 → 生成。

与 A15 的 CERetriever 完全同口径：
  · Qwen3-Reranker 模板（<Instruct>/<Query>/<Document> + <think> 空块）
  · YES=9693 / NO=2152 的 logit 差作为分数
  · 页文本 >3200 字符切 2 段，取 max 分
  · fused = 0.5/(60+粗排rank) + 0.5/(60+CE rank)

用法：python run_ce.py [--n 200] [--cand 60] [--conc 2]
输出：arm_ce.jsonl（与 arm_gold/arm_ret 同结构）
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import entity as E
import q4
import search as S

RR = os.environ.get("CE_MODEL", "D:/RAG/table_qa/models/qwen3_reranker_base")
TPL = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
       "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
       "<|im_end|>\n<|im_start|>user\n<Instruct>: {ins}\n<Query>: {q}\n<Document>: {d}"
       "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
INS = "Given a financial question, retrieve the report page that contains the answer"
YES, NO = 9693, 2152

SYS = ("You are a financial analyst answering from a company's 10-K excerpt. "
       "Answer in at most 90 words. Use ONLY the provided context; quote the exact "
       "figures and wording you rely on. If the context does not contain the answer, "
       "say 'The provided context does not answer this.'")


def chunks(text, cap=3200):
    if len(text) <= cap:
        return [text]
    lines = text.split("\n")
    half, acc, parts = len(text) / 2, 0, [[], []]
    for ln in lines:
        parts[0 if acc < half else 1].append(ln)
        acc += len(ln) + 1
    return ["\n".join(p)[:cap] for p in parts if p]


class CE:
    def __init__(self, max_len=1024, batch=16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        is_adapter = os.path.exists(os.path.join(RR, "adapter_config.json"))
        base_dir = os.environ.get("CE_BASE", "")
        if is_adapter:
            if not base_dir or not os.path.isdir(base_dir):
                raise SystemExit(f"{RR} 是 LoRA 适配器，需要 CE_BASE 指向本地基座目录")
            from peft import PeftModel
            self.tok = AutoTokenizer.from_pretrained(base_dir)
            base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16,
                                                        device_map="cuda")
            self.mdl = PeftModel.from_pretrained(base, RR).merge_and_unload().eval()
        else:
            self.tok = AutoTokenizer.from_pretrained(RR)
            self.mdl = AutoModelForCausalLM.from_pretrained(
                RR, dtype=torch.bfloat16, device_map="cuda").eval()
        self.max_len, self.batch = max_len, batch
        print(f"[CE] {RR}{' (+LoRA)' if is_adapter else ''} loaded", flush=True)

    def score(self, q, pages_text):
        pairs = []
        for i, t in enumerate(pages_text):
            for ch in chunks(t):
                if len(ch.strip()) >= 20:
                    pairs.append((i, ch))
        sc = {}
        with self.torch.no_grad():
            for s in range(0, len(pairs), self.batch):
                b = pairs[s:s + self.batch]
                enc = self.tok([TPL.format(ins=INS, q=q, d=d) for _, d in b],
                               return_tensors="pt", padding=True, truncation=True,
                               max_length=self.max_len, add_special_tokens=False).to("cuda")
                hs = self.mdl.model(**enc).last_hidden_state
                idx = enc["attention_mask"].sum(1) - 1
                lg = self.mdl.lm_head(hs[self.torch.arange(len(b)), idx])
                v = (lg[:, YES] - lg[:, NO]).float().cpu().numpy()
                for (i, _), x in zip(b, v):
                    sc[i] = max(sc.get(i, -9e9), float(x))
        return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--cand", type=int, default=60)
    ap.add_argument("--conc", type=int, default=2)
    ap.add_argument("--tag", default="ce", help="输出 arm_{tag}.jsonl")
    ap.add_argument("--items", default="sampled_qual.jsonl")
    ap.add_argument("--scope", default="topk", choices=["topk", "report"],
                    help="topk=全库 top-cand；report=实体命中的报告全页 ∪ 全库 top-20")
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.items, encoding="utf-8")][: a.n]
    out = Path(f"arm_{a.tag}.jsonl")
    done = set()
    if out.exists():
        done = {json.loads(l)["qid"] for l in out.open(encoding="utf-8")}
    todo = [x for x in items if x["qid"] not in done]
    print(f"待做 {len(todo)}｜候选 {a.cand}", flush=True)

    d = S.load()
    S.encoder()
    meta, pages, V = d["meta"], d["pages"], d["vecs"]
    NEG = __import__("re").compile(r"exhibit\s+index|table\s+of\s+contents|^\s*signatures\s*$",
                                   __import__("re").I | __import__("re").M)
    neg = np.array([bool(NEG.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                    for p in pages])
    tick = {}
    for i, m in enumerate(meta):
        tick.setdefault(m["ticker"], []).append(i)
    tick = {t: np.array(v, dtype=np.int32) for t, v in tick.items()}
    ents = E.Entity()
    ce = CE()

    def one(it):
        t0 = time.time()
        q = it["text"]
        qv = S.embed([q])[0]
        sc = V.astype(np.float32) @ qv
        hit, _ = ents.find(q)
        hit = [t for t in hit if t in tick]
        if hit:
            sc[np.concatenate([tick[t] for t in hit])] += 0.15
        sc[neg] -= 0.10
        if a.scope == "report" and hit:
            # 限域：目标报告全部页 ∪ 全库 top-20（后者是实体判错时的兜底）
            scoped = np.concatenate([tick[t] for t in hit])
            if len(scoped) > 400:
                scoped = scoped[np.argsort(-sc[scoped])[:400]]
            g20 = np.argsort(-sc)[:20]
            cand = np.union1d(scoped, g20)
            cand = cand[np.argsort(-sc[cand])]
        else:
            cand = np.argsort(-sc)[: a.cand]
        cs = ce.score(q, [pages[i]["text"] for i in cand])
        cs = {int(cand[i]): v for i, v in cs.items()}      # 候选局部下标 → 全局页号
        coarse = {int(p): r for r, p in enumerate(cand)}
        ce_rank = {int(p): r for r, (p, _) in enumerate(sorted(cs.items(), key=lambda x: -x[1]))}
        fused = {p: 0.5 / (60 + coarse[p]) + 0.5 / (60 + ce_rank[p]) for p in cs}
        top = [p for p, _ in sorted(fused.items(), key=lambda x: -x[1])[:5]]
        ctxs = [pages[p]["text"] for p in top]
        ids = [meta[p]["doc_id"] for p in top]
        ctx = "\n\n---\n\n".join(f"[page {i+1}]\n{c}" for i, c in enumerate(ctxs))
        ans, usage = q4.chat([{"role": "system", "content": SYS},
                              {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION: {q}"}],
                             max_tokens=600)
        return {"qid": it["qid"], "category": it["category"], "question": q,
                "contexts": ctxs, "doc_ids": ids, "answer": ans, "usage": usage,
                "secs": round(time.time() - t0, 1)}

    t0, ok, fail = time.time(), 0, 0
    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(a.conc) as ex:
        futs = {ex.submit(one, it): it for it in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            ok += bool(r["answer"])
            fail += (not r["answer"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(todo)}｜成功 {ok} 失败 {fail}｜{el/i:.1f}s/题"
                      f"｜eta {(len(todo)-i)*el/i/60:.1f} min", flush=True)
    print(f"完成：成功 {ok}｜失败 {fail}｜{(time.time()-t0)/60:.1f} min → {out}")


if __name__ == "__main__":
    main()
