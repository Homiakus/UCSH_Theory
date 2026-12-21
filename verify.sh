#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 verify_ucsh_theory.py
python3 verify_curvature.py
OPENBLAS_NUM_THREADS=1 python3 verify_dynamic.py
python3 verify_lorentzian.py
python3 verify_form_factors.py
python3 verify_obstruction.py
python3 verify_covariant.py
python3 verify_extension.py
OPENBLAS_NUM_THREADS=1 python3 verify_scattering.py
OPENBLAS_NUM_THREADS=1 python3 verify_continuum.py
OPENBLAS_NUM_THREADS=1 python3 verify_mixing.py
OPENBLAS_NUM_THREADS=1 python3 verify_gauge_mixing.py
OPENBLAS_NUM_THREADS=1 python3 verify_unitarity_bounds.py
OPENBLAS_NUM_THREADS=1 python3 verify_multichannel_smatrix.py
OPENBLAS_NUM_THREADS=1 python3 verify_spectral_causality.py
OPENBLAS_NUM_THREADS=1 python3 verify_uv_completion.py
OPENBLAS_NUM_THREADS=1 python3 verify_su3_gauge_mixing.py
OPENBLAS_NUM_THREADS=1 python3 verify_sm_gauge_product.py
OPENBLAS_NUM_THREADS=1 python3 verify_sm_rg_running.py
OPENBLAS_NUM_THREADS=1 python3 verify_sm_thresholds.py
OPENBLAS_NUM_THREADS=1 python3 verify_higgs_stability.py
OPENBLAS_NUM_THREADS=1 python3 verify_anisotropic_gravity.py
python3 verify_ucsh_z3_proofs.py
lean --version
lean -o "$tmp/UCSHTheoryProofs.olean" UCSHTheoryProofs.lean
{
  echo 'import UCSHTheoryProofs'
  awk '/^theorem / {print "#print axioms UCSHTheory." $2}' UCSHTheoryProofs.lean
} > "$tmp/Check.lean"
LEAN_PATH="$tmp" lean "$tmp/Check.lean" > "$tmp/axioms"
cat "$tmp/axioms"
if grep -q 'sorryAx' "$tmp/axioms"; then exit 1; fi

# Optional second stage. Use a prepared Mathlib path or Lake's environment.
if [ "${1:-}" = "--mathlib" ]; then
    if [ -z "${UCSH_MATHLIB_PATH:-}" ]; then
        UCSH_MATHLIB_PATH=$(lake env printenv LEAN_PATH)
    fi
    export LEAN_PATH="$tmp:$UCSH_MATHLIB_PATH"
    lean -o "$tmp/UCSHOperators.olean" UCSHOperators.lean
    {
        echo 'import UCSHOperators'
        awk '/^theorem / {print "#print axioms UCSHOperators." $2}' UCSHOperators.lean
    } > "$tmp/OperatorsCheck.lean"
    lean "$tmp/OperatorsCheck.lean" > "$tmp/operator_axioms"
    cat "$tmp/operator_axioms"
    if grep -q 'sorryAx' "$tmp/operator_axioms"; then exit 1; fi
fi
