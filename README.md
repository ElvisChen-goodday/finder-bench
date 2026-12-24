# FinDER page-level RAG benchmark — reproduction and improvements

A from-scratch reproduction of the **FinDER** benchmark (Choi et al., ICLR'25 *Advances in
Financial AI*, [arXiv 2504.15800](https://arxiv.org/abs/2504.15800)) on a **page-level** corpus,
plus a router, two rerankers and an ablation trail of what did and did not work.

**Headline (679 held-out questions, 30 companies never seen in training):**
RAGAS `answer_correctness` **0.464** overall — **0.461** on the 574 narrative questions vs
**0.3006** reported by the paper for qualitative questions, and **0.481** on the 105 numeric
questions vs **0.2282** for quantitative ones.
On the numeric subset our hard metric is **Tol 24.8% / EM 22.9%**.

---

## 1. What this repo contains

| | |
|---|---|
| Corpus | 497 real 10-K filings → **77,082 pages** (251 MB of text), 54,413 GFM tables |
| Retrieval | BGE-M3 page vectors + entity-scoped BM25, reranked by a 0.6B cross-encoder |
| Routing | DeBERTa-v3-small (two variants averaged, 38 ms median per question, no LLM call) |
| Evaluation | RAGAS four metrics (batched implementation) + Tol/EM for numeric answers |
| Test split | 574 narrative + 105 numeric = **679 questions from 30 held-out companies** |

The corpus itself, the model weights and the FinDER labels are **not** in this repo — see
[§5](#5-reproducing) and [LICENSE](LICENSE).

## 2. Results

Held-out test set, mixed 679 questions, router decides per question (no pre-sorting).

| Metric | All 679 | Narrative 574 | Numeric 105 |
|---|---|---|---|
| faithfulness | 0.901 | 0.905 | 0.884 |
| context_recall | 0.569 | 0.588 | 0.461 |
| context_precision | 0.651 (n=604) | 0.696 (n=510) | 0.404 (n=94) |
| answer_correctness | **0.464** | **0.461** | **0.481** |
| Tol / EM (numeric only) | — | — | **24.8% / 22.9%** |

`context_precision` is averaged over 604 of 679 questions: the judge discards a question
when its relevance verdicts do not line up with the retrieved chunk list (`ragas_batch.py`),
and 75 questions hit that path. The other three metrics cover all 679. Means are over the
non-null subset, so that row is not on the same denominator as its neighbours.

### Versus the paper (RAGAS against RAGAS)

| Subset | Metric | Ours | Paper | Δ |
|---|---|---|---|---|
| narrative (vs *qualitative*) | answer_correctness | **0.461** | 0.3006 | **+16.0 pp** (directional; see caveats) |
| narrative | faithfulness | 0.905 | 85.46 | +5.0 pp (uncalibrated†; ≈ on par after correction) |
| numeric (vs *quantitative*) | answer_correctness | **0.481** | 0.2282 | **+25.3 pp** (directional; see caveats) |
| numeric | faithfulness | 0.884 | 81.66 | +6.7 pp (uncalibrated†; ≈ on par after correction) |

† Calibration note: our batched faithfulness implementation is measured ~0.103 looser than stock
`ragas` on the same 10 samples, so 0.905 ≈ 0.80 and 0.884 ≈ 0.78 on the official scale — i.e.
**on par** with the paper's 85.46 / 81.66, not ahead. `answer_correctness` implementation
difference is ±0.04 and direction-unstable, so it is not adjusted; the paper-side judge model is
undisclosed and our answers are longer (mean 163 vs asked ≤90 words), so all deltas are directional,
not like-for-like.

**Caveats that apply to every row above.** The paper's judge model is undisclosed; ours is
Qwen4-35B-A3B, so the gap cannot be read as a precise system difference. The implementation
calibration and answer-length caveat are in the footnote above.

> Do **not** discount our RAGAS scores with our own Tol numbers. RAGAS is lenient on numeric
> answers (the same answers score 0.463 RAGAS vs 0.257 Tol), but the paper is evaluated with
> RAGAS too — that leniency is a property of the metric, borne equally by both sides.
> Tol/EM are reported only as an internal vertical axis and never enter the paper comparison.

### Retrieval-only ablation (448 narrative questions with a locatable gold page)

| Ranker / candidate pool | R@1 | R@3 | R@5 |
|---|---|---|---|
| dense top-60 + RRF fusion (baseline) | 27.9% | 46.9% | 54.5% |
| dense top-60 + pure CE | 27.7% | 51.1% | 59.4% |
| dense top-60 ∪ entity-scoped BM25 + pure CE | **28.8%** | **54.5%** | **63.8%** |
| dense top-100 + pure CE (control) | 22.3% | 42.4% | 51.3% |

### Routing ablation (679 held-out questions)

| Router | numeric recall | narrative misroute | cost |
|---|---|---|---|
| keyword rules | 63.9% | — | 0 |
| LLM (Qwen4, 6-shot) | 74.0% | 15.7% | one LLM round-trip per question |
| BGE-M3 + logistic regression | 88.6% | 14.8% | <10 ms (linear head on a 1024-d vector) |
| **DeBERTa-v3-small, two variants averaged** | **88.6%** | **6.3%** | **38 ms median** (210 calls, one 16 GB GPU; `bench_route.py`) |

## 3. Architecture

```
10-K HTML ──html2pages.py──▶ pages.jsonl (77,082 pages, tables kept as GFM)
                              │
                              ├── build_index.py ──▶ vectors.npy (BGE-M3, 1024-d)
                              ├── build_tables.py ─▶ page_nums / row labels
                              └── entity.py ───────▶ company from XBRL registrant name + ticker

query ─▶ ① entity recognition   (hit → +0.15 on that company's pages; negative pages −0.10)
      ─▶ ② route.py             (DeBERTa ×2 averaged, thr 0.5 → numeric | narrative)
      ─▶ ③ candidates
             narrative: dense top-60 ∪ entity-scoped BM25 top-60   (~87 pages)
             numeric  : A15 dual path (table lane: dense/BM25/row-label RRF,
                        text lane: dense/BM25 RRF)                    (~44 pages)
      ─▶ ④ rerank: pure CE (no RRF fusion) → top-5
             narrative → ce_narrative (Qwen3-Reranker-0.6B + LoRA r=16)
             numeric   → reranker_number
      ─▶ ⑤ answer
             narrative: prose with a quote. The prompt asks for ≤90 words and the model
                        did not comply — measured over the 550 questions routed to this
                        lane: mean 163 words, median 148, 367/550 above 90 (max 452)
             numeric  : one arithmetic line, then a final `ANSWER: <number>` line.
                        A two-state judge (PASS/FIX) runs after it, but in the reported
                        run it only retries answers whose ANSWER line is missing —
                        that is `--judge-mode format`, the default. `--judge-mode a15`
                        lets a FIX verdict re-solve a well-formed answer too; measured
                        on 105 numeric questions it changes nothing (p=0.51)
      ─▶ ⑥ evaluation: RAGAS four metrics (all) + Tol/EM (numeric only)
```

![finder-bench architecture](architecture.png)

## 4. Negative results (measured — do not repeat)

| Attempt | Result |
|---|---|
| RRF fusion of dense and CE ranks | R@5 54.5% vs 59.4% for pure CE — fusion dilutes the reranker |
| Expanding the dense pool to top-100 | R@5 −8.1 pp; extra candidates crowd out the gold page |
| Keyword-rule router | precision 31.9% / recall 63.9% |
| LLM self-reported confidence for routing | useless — false negatives and true positives both report 0.8 |
| Strong-marker rule as a recall bias | numeric Tol 21.0% → 21.9% only |
| "Write the formula first" routing prompt | recall 40%; the model answers `NONE` |
| One unified contract with `ANSWER:` **first** | Tol collapsed to 4.8% — it forces a guess before the arithmetic |
| One unified contract, `ANSWER:` last + ≤90 words | Tol 3.8% — still worse than the per-route contract |
| Balanced class weights (dropping the 1.6× numeric bias) | at equal recall, narrative misroutes 55 vs 48 — the bias was not the cause |
| FIX-driven re-solve, A15 semantics (`--judge-mode a15`) | fires 47/105 re-solves instead of 9, accuracy 26.7% → 23.8% Tol, paired 3 better vs 6 worse, McNemar p=0.51 — the judge rewrites the number without seeing the wrong row/year |

## 5. Reproducing

Every script is single-file Python; paths come from `config.py` (`FINDER_HTML_DIR`,
`FINDER_MODELS`) and are relative to the repo root, so no script carries an absolute path.
`q4.py` has no default endpoint: it raises on the first call if `Q4_BASE` is unset, while
`--help` and the GPU-only phases still run. Import graph:

```
html2pages.py ──────▶ pages.jsonl            (needs the 10-K HTML tree)
build_index.py ─────▶ vectors.npy            (BGE-M3)
build_tables.py ────▶ page_nums.pkl, rowlabels.jsonl, tables_structured.jsonl
entity.py ──────────▶ company recognition     (used by everything downstream)
build_train.py ─────▶ test_locked.jsonl (574) + train_pairs.jsonl + results/label_report.json
make_ragnum.py ─────▶ test_num.jsonl (105)   (numeric questions, same holdout companies)
make_mixed.py ──────▶ items_mixed.jsonl / gold_mixed.jsonl   (seed 42, interleaved)
build_route_ds.py ──▶ route_ds.jsonl         (router training/eval set)
search.py ──────────▶ dense retrieval         (library)
dualpath.py ────────▶ A15 dual-path retrieval (library, imports pilot_a15)
route.py ───────────▶ router                  (llm | clf | deberta)
run_batch.py ───────▶ two-phase runner        (GPU retrieval+CE, then API generation)
ragas_batch.py ─────▶ RAGAS scoring           (batched)
export_results.py ──▶ results/*.jsonl         (strips question and page text)
rescore.py ─────────▶ results/metrics.json    (from the shipped files)
```

```bash
# 0. environment — run everything from the repo root
python -m pip install -r requirements.txt
export Q4_BASE=http://localhost:8001/v1 Q4_MODEL=<served model name> Q4_RPM=26
export FINDER_HTML_DIR=10-k FINDER_MODELS=models     # defaults; override if your layout differs

# 1. corpus (not shipped): the FinDER release ships 10-k.zip
#    https://huggingface.co/datasets/Linq-AI-Research/FinDER  ->  10-k.zip
python html2pages.py --zip 10-k.zip      # -> pages.jsonl (unzips to a temp dir first)
#    already unzipped?   python html2pages.py 10-k
#    smoke test:         python html2pages.py --zip 10-k.zip --limit 5 --out smoke.jsonl
python build_tables.py           # -> tables_structured.jsonl / rowlabels.jsonl / page_nums.pkl
python build_index.py            # -> vectors.npy   (positional: maxlen=1024, batch=32)

# 2. questions and the company-level split (needs finder.parquet from the dataset repo)
python build_train.py            # -> test_locked.jsonl (574 narrative) + train_pairs.jsonl
                                 #    + results/label_report.json, whose holdout_tickers every later
                                 #      step reuses, so no company leaks across a boundary
python make_ragnum.py            # -> test_num.jsonl (105 numeric, same held-out companies)
python gold_numbers.py           # -> gold_numbers.jsonl: the numeric gold value per question,
                                 #    extracted once by the LLM and cached (needs Q4_BASE).
                                 #    export_results.py / score_*.py refuse to run without it.

# 3) rerankers: put Qwen3-Reranker-0.6B in ./models, then train the narrative adapter
#    needs a 40 GB GPU (measured peak ~34 GB; max_len=2048, bs=4 x accum=4, ~33 min);
#    a 16 GB card is enough for inference/retrieval, not for this training step
python train_ce.py               # -> ce_narrative/ (LoRA r=16, 14,890 pairs)

# 4. router
python build_route_ds.py         # -> route_ds.jsonl (5,703 rows: 5,024 train / 679 test)
python train_deberta.py          # -> deberta_route/ + deberta_bal/ (~1 min)

# 5. the 679-question mixed run, exactly as reported
python make_mixed.py             # -> items_mixed.jsonl / gold_mixed.jsonl (seed 42, interleaved)
export ROUTE_MODE=deberta ROUTE_DEB_THR=0.5
python run_batch.py --items items_mixed.jsonl --n 679 --tag mix679 \
       --route auto --pool auto --rank ce --judge
python ragas_batch.py --arm mix679 --n 679 --gold gold_mixed.jsonl --chunk 15

# 6. results and checks
python export_results.py         # -> results/*.jsonl  (needs gold_numbers.jsonl from step 2)
python rescore.py                # -> results/metrics.json
python selftest.py               # 22/22 passed, no data or GPU needed
python verify_results.py         # offline checks: README vs shipped results/*.json + Python syntax
```

The reranker LoRA training step (`train_ce.py`) needs a **40 GB GPU** (measured peak ~34 GB).
Inference/retrieval/CE reranking (and DeBERTa routing training) fit on a **16 GB GPU**; the
"one 16 GB consumer GPU" hardware note refers to the end-to-end inference run, not to training.

Three things that are easy to get wrong:

- `test_locked.jsonl` comes from `build_train.py`. The older `sample_qual.py` only draws a
  200-question stratified sample for diagnostics and produces neither 574 nor 105 questions.
- `html2pages.py` writes `pages.jsonl` in the working directory unless `--out` says otherwise;
  `build_index.py` and `build_tables.py` read `./pages.jsonl` next, so keep the default.
- `items_mixed.jsonl` has to be built by `make_mixed.py`; without it `run_batch.py` has nothing
  to read.

If the FinDER labels are missing, `rescore.py` still recomputes the RAGAS aggregates and the
routing statistics, but it does **not** blank the Tol/EM block: it carries the shipped values
through, writes `results/metrics_nolabel.json`, and leaves `results/metrics.json` alone.

Hardware used: one **16 GB** consumer GPU for inference (retrieval + reranking, batch 48 ≈ 22
pairs/s), one **40 GB** GPU for reranker LoRA training (`train_ce.py`, peak ~34 GB), and a
26 requests/minute LLM endpoint for generation and judging.

## 6. Shipped artifacts

| File | Produced by | Contents |
|---|---|---|
| `results/answers_mix679.jsonl` | `run_batch.py` → `export_results.py` | our answers, routing decision, retrieved doc ids (no page text) |
| `results/ragas_mix679.jsonl` | `ragas_batch.py` | per-question RAGAS scores |
| `results/routing_mix679.jsonl` | `export_results.py` | route + pool + subset boolean per id |
| `results/retrieval_numeric.json` | `eval_ret_105.py` | R@1/3/5 for both lanes on the 95 numeric questions with a gold page |
| `results/judge_ablation.json` | `eval_judge_ablation.py` | **local diagnostic only**: format vs a15 judge mode on the 105 numeric questions; needs two local run files that are **not shipped**, so it cannot be independently recomputed from the shipped JSONs |
| — | `bench_route.py` | router latency (38 ms median, 210 calls) |
| `results/metrics.json` | `rescore.py` | RAGAS / routing / numeric Tol-EM aggregates, incl. `ragas_n_valid` per metric/subset; retrieval and judge ablations live in the JSONs below |
| `results/mcnemar.json` | `eval_mcnemar.py` | 448-question paired base-vs-narrative significance (R@1/3/5) |
| `results/pool_result_local.json` | `eval_pool_local.py` | 448-question dense60 / dense100 / union R@k (narrative CE) |
| `results/pure_ce_448.json` | `eval_pure_ce.py` | 448-question RRF vs pure CE R@k (base / narrative) |
| `results/rerank_eval.json` | one-off 150-question eval | base / unified / narrative R@k on the **150-question subset** (not the 448-question table) |
| `results/label_report.json` | `build_train.py` | company-level split stats + `holdout_tickers` (consumed by later steps) |
| `results/clf_meta.json` | `train_route_clf.py` | BGE-M3 logistic-regression router metadata (`n_train` / `n_test` / `train_acc`) |
| `architecture.html`, `architecture.png` | hand-built SVG + headless screenshot | the detailed architecture diagram described in §3 |

Scripts here are meant to be **run, not imported**: most execute their work at import time by
design, so `import run_batch` would start a run. `config.py` and `metrics.py` are the only
importable libraries. Scripts named `diag_*`, `cmp_*`, `bench_*` and `check_*` are the one-off
analyses behind the negative-results table — they need the local run files and are not part of
the reproduction path.

`judge_mode` / `judge_verdicts` are `null` in the shipped `answers_mix679.jsonl`: that run predates the
flag. It used the only behaviour the code had at the time, which `--judge-mode format` now names.

Question text, gold answers, page text and model weights are deliberately excluded — see
[LICENSE](LICENSE). Chinese working logs (early retrieval notes, full per-section results) are
kept under [`docs/historical/`](docs/historical/) for provenance (superseded logs — do not cite
their numbers); the English README is the authoritative summary.

## 7. Limitations

- **Judge ablation is a local diagnostic**: `results/judge_ablation.json` needs the two local
  format/a15 run files that are not shipped. Only the summary JSON is published; the paired
  format-vs-a15 comparison cannot be recomputed from the shipped results alone.
- **Answers are much longer than the prompt asked for.** The narrative prompt requests ≤90
  words; the model ignored it. Measured on the shipped answers: over the **550 questions routed
  to the narrative lane**, mean **163 words**, median 148, **367 (67%) above 90**, max 452; over
  the 574 gold-narrative questions, mean 159, median 141, 377 above 90 (whitespace tokenisation).
  Longer answers carry more claims, which makes RAGAS `answer_correctness` and `faithfulness`
  somewhat more forgiving — so the narrative comparison with the paper is **not** like-for-like
  on answer length, and a version that actually enforces 90 words would score lower. The prompt
  is left as it was run; this is a documented property of the result, not a corrected one.
- **Numeric accuracy is the weak point**: Tol 24.8%. Errors are wrong row / wrong fiscal year,
  not wrong arithmetic. The judge cannot see them: under A15 semantics it re-solved 47 of
  105 questions and the accuracy difference was nil (3 better, 6 worse, p=0.51;
  `results/judge_ablation.json`). In the reported run (`--judge-mode format`) it recovered
  9 unparsable answers and nothing else.
- **Gold page in top-5 only 46.3%** on the numeric subset (95 of the 105 questions have a
  uniquely locatable gold page; `results/retrieval_numeric.json`). Retrieval, not generation, is
  the binding constraint there — the narrative path over the same questions scores 47.4%.
- **`context_precision` 0.404 on numeric questions** reflects a construct mismatch (table pages
  judged against prose answers), not a retrieval failure.
- **Same-model judging**: generation and RAGAS judging both use Qwen4; no third-party judge
  cross-check has been run.
- **The full 5,703 questions are not reported**: 4,246 of them share companies with the
  reranker's training data, so they would be contaminated. Only the 679-question held-out split
  is clean.
- **Entity misses** (~20% of the full dataset) fall back to unrestricted dense retrieval; that
  path is diagnosed but not improved.

## 8. Citation

If you use the benchmark, cite the original authors:

```bibtex
@inproceedings{choi2025finder,
  title     = {FINDER: Financial Dataset for Question Answering and Evaluating Retrieval-Augmented Generation},
  author    = {Choi, Chanyeol and Kwon, Jihoon and Ha, Jaeseon and Choi, Hojun and Kim, Chaewoon and Lee, Yongjae and Sohn, Jy-yong and Lopez-Lira, Alejandro},
  booktitle = {ICLR 2025 Advances in Financial AI},
  year      = {2025},
  note      = {arXiv:2504.15800}
}
```

## 9. License

Code: MIT (see [LICENSE](LICENSE)). The FinDER dataset and the 10-K filings remain the property
of their original authors and the SEC respectively; nothing derived from them is redistributed
here.
