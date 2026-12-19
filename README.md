# UCSH 4.1 — A semifinite Wick–Krein model

[Manuscript (PDF)](UCSH_Theory_Manuscript.pdf) · [LaTeX](UCSH_Theory_Manuscript.tex) · [Аудит и открытые задачи](docs/AUDIT_RU.md)

The paper constructs a periodic Fourier model in a type II∞ factor. It proves a trace growth law and computes the change in the leading spectral moment caused by a sharp cutoff. Its connection to GFT, gravitational dynamics and matter is an open research problem.

## Curved product benchmark

Section 6 extends the doubled operator to a static circle times a closed spin three-manifold. For a round spatial sphere the direct spectrum and the local heat coefficient give the same leading filtered trace, −πab/(4s). A mass shift restores a volume term of order m²/s. See [calculations and limitations in Russian](docs/CURVATURE_RU.md).

## Reproduce the checks

Run from the repository root with Python 3.10+, Z3 (CLI or shared library), Lean 4 and a TeX distribution.

```sh
sh verify.sh
latexmk -pdf -halt-on-error UCSH_Theory_Manuscript.tex
```

| File | Scope |
|---|---|
| [Python](verify_ucsh_theory.py) | Seven numerical and algebraic regressions, including 625 Fourier blocks |
| [Curvature](verify_curvature.py) | Three direct mode tests for curvature, scale mixtures and mass sensitivity |
| [SMT](verify_ucsh_z3_proofs.py) | Eight unsatisfiable queries and three expected satisfiable counterexample cases |
| [Lean](UCSHTheoryProofs.lean) | 11 lemmas compiled and re-imported with Lean 4.10.0. The four new lemmas concern integer coefficient arithmetic only |
| [Paper](UCSH_Theory_Manuscript.tex) | Analytic arguments requiring independent review |

The cosmological input N = 981/16, the unification scales and the electromagnetic threshold shift are assumptions. No calculated halo radius, relic abundance, unique generation count or two-loop prediction is claimed.

## History

[Version 3 snapshot](https://github.com/Homiakus/UCSH_Theory/tree/c8bb6b9e76c2ec40820b4ac21545b743dd9de4a8) preserves the full previous paper and experiments. The two monographs in docs/monographs are historical proposals. The audit records which claims are withdrawn. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
