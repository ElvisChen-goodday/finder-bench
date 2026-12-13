"""Self-test for the scoring logic — runs with no data, no GPU, no API key.

    python selftest.py      ->  n/n passed
"""
from metrics import decimals, em_hit, numbers_in, parse_answer, tol, tol_hit

CASES = []


def check(name, got, want):
    CASES.append((name, got, want))


# tolerance
check("tol scales with |gold|", round(tol(111.5), 8), round(1e-4 + 1e-3 * 111.5, 8))
check("tol positive tiny gold", tol(0.0) > 0, True)
check("exact hit", tol_hit(111.5, 111.5), True)
check("within 0.1% hit", tol_hit(111.61, 111.5), True)
check("beyond 0.1% miss", tol_hit(112.5, 111.5), False)
check("percent/fraction conversion accepted", tol_hit(0.18, 18.0), True)
check("percent both ways accepted", tol_hit(18.0, 0.18), True)
check("thousand-scale is NOT auto-converted", tol_hit(5381.343, 5381343.0), False)
check("None never hits", tol_hit(None, 1.0), False)

# exact match at gold precision
check("decimals of 111.5", decimals(111.5), 1)
check("decimals of 24", decimals(24.0), 0)
check("EM rounds to gold decimals", em_hit(111.54, 111.5), True)
check("EM rejects wrong value", em_hit(111.6, 111.5), False)

# answer-line parsing
check("parse plain", parse_answer("ANSWER: 111.5"), 111.5)
check("parse with dollar", parse_answer("ANSWER: $986.19"), 986.19)
check("parse with commas", parse_answer("ANSWER: 5,381,343"), 5381343.0)
check("parse lowercase", parse_answer("answer: 42.2"), 42.2)
check("absent line -> None", parse_answer("The context does not answer this."), None)
check("NOT_FOUND -> None", parse_answer("ANSWER: NOT_FOUND"), None)
check("NOT_FOUND variant -> None", parse_answer("ANSWER: not found"), None)

# numbers in free text
check("numbers_in finds all", numbers_in("grew from 1,200 to 1,500 (+25%)"),
      [1200.0, 1500.0, 25.0])
check("numbers_in empty", numbers_in("no digits here"), [])

passed = sum(1 for _, got, want in CASES if got == want)
for name, got, want in CASES:
    if got != want:
        print(f"FAIL {name}: got {got!r} want {want!r}")
print(f"{passed}/{len(CASES)} passed")
raise SystemExit(0 if passed == len(CASES) else 1)
