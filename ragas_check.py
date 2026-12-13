"""用**真 ragas 库**在小样本上跑同样四指标，与批处理实现对照（校准一致性）。

用法：Q4_BASE=http://localhost:8001/v1 python ragas_check.py --arm gold --n 5
输出：check_{arm}.jsonl + 控制台打印与 batch_{arm}.jsonl 的逐题差
"""
import argparse
import json
import os
import time
from pathlib import Path

_host = os.environ.get("Q4_BASE", "").split("//")[-1].split("/")[0].split(":")[0]
os.environ.setdefault("NO_PROXY", ",".join(x for x in (_host, "localhost", "127.0.0.1") if x))
os.environ.setdefault("no_proxy", os.environ["NO_PROXY"])

import httpx  # noqa: E402
import numpy as np  # noqa: E402

import q4  # noqa: E402
import ragas_eval  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="gold")
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()

    from openai import OpenAI
    from ragas import evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.llms import llm_factory
    from ragas.run_config import RunConfig
    import ragas.metrics as M

    rows = [json.loads(l) for l in open(f"arm_{a.arm}.jsonl", encoding="utf-8")
            if json.loads(l)["answer"]][: a.n]
    gold = {json.loads(l)["qid"]: json.loads(l) for l in open("sampled_qual.jsonl", encoding="utf-8")}

    client = OpenAI(api_key=q4.KEY, base_url=q4.BASE, max_retries=2,
                    http_client=httpx.Client(trust_env=False, timeout=300))
    _orig = client.chat.completions.create

    def _create(*args, **kw):
        q4._limit()
        eb = dict(kw.get("extra_body") or {})
        eb.setdefault("chat_template_kwargs", {"enable_thinking": False})
        kw["extra_body"] = eb
        kw["max_tokens"] = 4096
        return _orig(*args, **kw)

    client.chat.completions.create = _create
    llm = llm_factory(q4.MODEL, provider="openai", client=client)
    emb = ragas_eval.BgeEmbeddings()

    ms = []
    for name in ("faithfulness", "context_recall", "context_precision", "answer_correctness"):
        m = getattr(M, name)
        m.llm = llm
        if name == "answer_correctness":
            m.embeddings = emb
        ms.append(m)

    samples = [SingleTurnSample(user_input=r["question"], response=r["answer"],
                                retrieved_contexts=r["contexts"],
                                reference=gold[r["qid"]]["gold"]) for r in rows]
    t0 = time.time()
    res = evaluate(EvaluationDataset(samples=samples), metrics=ms,
                   run_config=RunConfig(max_workers=1, timeout=900))
    df = res.to_pandas()
    print(f"\n真 ragas：{len(rows)} 题，{round((time.time()-t0)/60,1)} 分钟")

    keys = ["faithfulness", "context_recall", "context_precision", "answer_correctness"]
    with Path(f"check_{a.arm}.jsonl").open("w", encoding="utf-8") as f:
        for k, (_, row) in enumerate(df.iterrows()):
            rec = {"qid": rows[k]["qid"], "category": rows[k]["category"]}
            for key in keys:
                v = row.get(key)
                rec[key] = float(v) if isinstance(v, (int, float, np.floating)) else None
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"{'指标':22s}{'真 ragas':>10s}{'批处理':>10s}{'差':>8s}")
    batch = {json.loads(l)["qid"]: json.loads(l) for l in open(f"batch_{a.arm}.jsonl", encoding="utf-8")} \
        if Path(f"batch_{a.arm}.jsonl").exists() else {}
    for key in keys:
        rv = [df[key].iloc[i] for i in range(len(df)) if not np.isnan(df[key].iloc[i])]
        bv = [batch[r["qid"]][key] for r in rows
              if r["qid"] in batch and isinstance(batch[r["qid"]].get(key), (int, float))]
        rm = float(np.mean(rv)) if rv else float("nan")
        bm = float(np.mean(bv)) if bv else float("nan")
        print(f"{key:22s}{rm:10.3f}{bm:10.3f}{bm-rm:+8.3f}")


if __name__ == "__main__":
    main()
