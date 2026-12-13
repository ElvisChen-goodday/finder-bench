"""Accuracy metrics shared by the scoring scripts and the self-test.

Kept dependency-free on purpose: a reader can verify the scoring logic without
downloading the corpus or owning a GPU.

    Tol(g)  = 1e-4 + 1e-3 * max(|g|, 1e-12)      # relative tolerance
    EM      = round(pred, decimals_of(gold)) == round(gold, decimals_of(gold))
"""
import re

ANSWER_RE = re.compile(r"ANSWER:\s*\$?(-?[\d,]*\.?\d+)", re.I)
NOT_FOUND_RE = re.compile(r"ANSWER:\s*(NOT_FOUND|not found|n/?a)\b", re.I)
NUM_RE = re.compile(r"-?\d[\d,]*\.?\d+")

SCALES = (1.0, 100.0, 0.01)   # accept unit conversion (percent vs fraction, thousands)


def tol(gold: float) -> float:
    """Relative tolerance used by FinDER-style numeric scoring."""
    return 1e-4 + 1e-3 * max(abs(gold), 1e-12)


def decimals(gold: float) -> int:
    """Number of decimals in the gold value as printed (trailing zeros dropped)."""
    s = f"{abs(gold):.10f}".rstrip("0")
    return len(s.split(".")[1]) if "." in s else 0


def parse_answer(text: str):
    """Return the number on the ANSWER line, or None if absent / NOT_FOUND."""
    if not text:
        return None
    if NOT_FOUND_RE.search(text):
        return None
    m = ANSWER_RE.search(text)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def tol_hit(pred, gold: float) -> bool:
    """True when pred matches gold within tolerance under some unit scale."""
    if pred is None:
        return False
    return any(abs(pred * s - gold) <= tol(gold) for s in SCALES)


def em_hit(pred, gold: float) -> bool:
    """True when pred rounds to the gold value at the gold's own precision."""
    if pred is None:
        return False
    d = decimals(gold)
    return any(round(pred * s, d) == round(gold, d) for s in SCALES)


def numbers_in(text: str):
    """All numbers appearing in free text (used for the retrieval-free 'contains' check)."""
    return [float(x.replace(",", "")) for x in NUM_RE.findall(text or "")]
