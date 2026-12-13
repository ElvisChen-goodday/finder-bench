"""用 RAGAS 评两臂：Faithfulness / ContextRecall / ContextPrecision / AnswerCorrectness。

判官 = Qwen4（与生成同族，存在自偏好，报告里必须标注）；
embedding（AnswerCorrectness 用）= 本地 BGE-M3。

用法：
  Q4_KEY=... python ragas_eval.py --arm ret --n 200 --conc 6 [--smoke 3]
输出：ragas_{arm}.jsonl（逐题分数）+ ragas_summary.json
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import q4


class BgeEmbeddings:
    """ragas 用的最小 embedding 适配（本地 BGE-M3，CLS + L2）。"""

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        name = "BAAI/bge-m3"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.mdl = AutoModel.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
        self.torch = torch

    def _enc(self, texts):
        torch = self.torch
        with torch.no_grad():
            e = self.tok(texts, padding=True, truncation=True, max_length=512,
                         return_tensors="pt").to("cuda")
            v = self.mdl(**e).last_hidden_state[:, 0].float()
            v = torch.nn.functional.normalize(v, dim=-1)
        return v.cpu().numpy()

    def embed_text(self, text, **kw):
        return self._enc([text])[0].tolist()

    def embed_texts(self, texts, **kw):
        return self._enc(list(texts)).tolist()

    def embed_query(self, text, **kw):
        return self.embed_text(text)

    def embed_documents(self, texts, **kw):
        return self.embed_texts(texts)

    async def aembed_text(self, text, **kw):
        return self.embed_text(text)

    async def aembed_texts(self, texts, **kw):
        return self.embed_texts(texts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="ret")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--conc", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()

    from openai import OpenAI
    from ragas import evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.llms import llm_factory
    from ragas.run_config import RunConfig
    try:
        from ragas.metrics.collections import (AnswerCorrectness, ContextPrecisionWithReference,
                                               ContextRecall, Faithfulness)
    except Exception:
        from ragas.metrics import (AnswerCorrectness, ContextPrecisionWithReference,
                                   ContextRecall, Faithfulness)

    rows = [json.loads(l) for l in open(f"arm_{a.arm}.jsonl", encoding="utf-8") if json.loads(l)["answer"]]
    gold = {json.loads(l)["qid"]: json.loads(l) for l in open("sampled_qual.jsonl", encoding="utf-8")}
    rows = [r for r in rows if r["qid"] in gold][: a.n]
    if a.smoke:
        rows = rows[: a.smoke]

    out_path = Path(f"ragas_{a.arm}.jsonl")
    done = set()
    if out_path.exists():
        done = {json.loads(l)["qid"] for l in out_path.open(encoding="utf-8")}
    todo = [r for r in rows if r["qid"] not in done]
    print(f"臂={a.arm}｜总 {len(rows)}｜已完成 {len(done)}｜待评 {len(todo)}｜每批 {a.chunk}", flush=True)

    client = OpenAI(api_key=q4.KEY, base_url=q4.BASE)
    _orig = client.chat.completions.create

    def _create(*args, **kw):
        q4._limit()                                   # 30 rpm 全局限速
        eb = dict(kw.get("extra_body") or {})
        eb.setdefault("chat_template_kwargs", {"enable_thinking": False})
        kw["extra_body"] = eb
        return _orig(*args, **kw)

    client.chat.completions.create = _create
    llm = llm_factory(q4.MODEL, provider="openai", client=client)
    emb = BgeEmbeddings()
    metrics = [Faithfulness(llm=llm), ContextRecall(llm=llm),
               ContextPrecisionWithReference(llm=llm),
               AnswerCorrectness(llm=llm, embeddings=emb)]

    t0 = time.time()
    for ci in range(0, len(todo), a.chunk):
        part = todo[ci:ci + a.chunk]
        samples = [SingleTurnSample(user_input=r["question"], response=r["answer"],
                                    retrieved_contexts=r["contexts"],
                                    reference=gold[r["qid"]]["gold"]) for r in part]
        res = evaluate(EvaluationDataset(samples=samples), metrics=metrics,
                       run_config=RunConfig(max_workers=1, timeout=600))
        df = res.to_pandas()
        cols = [c for c in df.columns
                if c not in ("user_input", "response", "retrieved_contexts", "reference")]
        with out_path.open("a", encoding="utf-8") as f:
            for k, (_, row) in enumerate(df.iterrows()):
                rec = {"qid": part[k]["qid"], "category": part[k]["category"]}
                for c in cols:
                    v = row[c]
                    rec[c] = float(v) if isinstance(v, (int, float, np.floating)) else v
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        print(f"  批 {ci//a.chunk + 1}：+{len(part)} 题｜累计 {len(done)+ci+len(part)}"
              f"｜{round((time.time()-t0)/60,1)} min", flush=True)

    all_rows = [json.loads(l) for l in out_path.open(encoding="utf-8")]
    cols = [c for c in all_rows[0] if c not in ("qid", "category")]
    summ = {"arm": a.arm, "n": len(all_rows), "minutes": round((time.time() - t0) / 60, 1),
            "judge": q4.MODEL, "generator": q4.MODEL, "ragas": "0.4.4",
            "scores": {c: float(np.mean([r[c] for r in all_rows if isinstance(r.get(c), (int, float))]))
                       for c in cols}}
    json.dump(summ, open(f"ragas_summary_{a.arm}.json", "w"), ensure_ascii=False, indent=2)
    print("\n", json.dumps(summ["scores"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
