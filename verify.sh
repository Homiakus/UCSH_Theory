#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 verify_ucsh_theory.py
python3 verify_curvature.py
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
