# UCSH 4.0 — A semifinite Wick–Krein model

[Manuscript (PDF)](UCSH_Theory_Manuscript.pdf) · [LaTeX](UCSH_Theory_Manuscript.tex) · [Аудит и открытые задачи](docs/AUDIT_RU.md)

The paper constructs a periodic Fourier model in a type II∞ factor. It proves a trace growth law and computes the change in the leading spectral moment caused by a sharp cutoff. Its connection to GFT, gravitational dynamics and matter is an open research problem.

## Reproduce the checks

Run from the repository root with Python 3.10+, Z3 (CLI or shared library), Lean 4 and a TeX distribution.

```sh
python3 verify_ucsh_theory.py
python3 verify_ucsh_z3_proofs.py
lean UCSHTheoryProofs.lean
latexmk -pdf -halt-on-error UCSH_Theory_Manuscript.tex
```

| File | Scope |
|---|---|
| [Python](verify_ucsh_theory.py) | Seven numerical and algebraic regressions, including 625 Fourier blocks |
| [SMT](verify_ucsh_z3_proofs.py) | Eight unsatisfiable queries and three expected satisfiable counterexample cases |
| [Lean](UCSHTheoryProofs.lean) | Split maps, conjugation, integer slope and charge and mass identities. Check locally before citing |
| [Paper](UCSH_Theory_Manuscript.tex) | Analytic arguments requiring independent review |

The cosmological input N = 981/16, the unification scales and the electromagnetic threshold shift are assumptions. No calculated halo radius, relic abundance, unique generation count or two-loop prediction is claimed.

## History

[Version 3 snapshot](https://github.com/Homiakus/UCSH_Theory/tree/c8bb6b9e76c2ec40820b4ac21545b743dd9de4a8) preserves the full previous paper and experiments. The two monographs in docs/monographs are historical proposals. The audit records which claims are withdrawn. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
