"""Paths and endpoints — overridable by environment, never absolute on disk.

Layout assumed when nothing is set (run every script from the repo root):

    ./10-k/                    the FinDER HTML tree (one .html per filing)
    ./models/qwen3_reranker_base      Qwen3-Reranker-0.6B
    ./models/qwen3_reranker_number    numeric-domain adapter (base or merged)
    ./models/qwen3_reranker_unified   table/numeric fine-tune used as a control
    ./ce_narrative/                   narrative LoRA adapter trained here
    ./pages.jsonl ./vectors.npy ...   built by html2pages.py / build_index.py

Environment variables:
    FINDER_HTML_DIR   default 10-k
    FINDER_MODELS     default models
    Q4_BASE           required by anything that generates or judges (no default:
                      silently pointing at someone else's endpoint is worse than
                      failing loudly); e.g. http://localhost:8001/v1
    Q4_MODEL          default Qwen4-35B-A3B-NVFP4
"""
import os
from pathlib import Path

HTML_DIR = Path(os.environ.get("FINDER_HTML_DIR", "10-k"))
MODELS = Path(os.environ.get("FINDER_MODELS", "models"))

CE_NARRATIVE = os.environ.get("CE_NARRATIVE", "./ce_narrative")
CE_BASE = str(MODELS / "qwen3_reranker_base")
CE_NUMBER = str(MODELS / "qwen3_reranker_number")
CE_UNIFIED = str(MODELS / "qwen3_reranker_unified")

# (adapter_dir, base_dir_or_None) pairs consumed by load_ce()
CE_PATHS = {
    "base": (CE_BASE, None),
    "number": (CE_NUMBER, None),
    "unified": (CE_UNIFIED, None),
    "narrative": (CE_NARRATIVE, CE_BASE),
}


def require(path, what="input"):
    """Fail loudly instead of degrading silently."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{what} not found: {p.resolve()}\n"
            f"  set FINDER_HTML_DIR / FINDER_MODELS, or see README §5 for how this file is built")
    return p
