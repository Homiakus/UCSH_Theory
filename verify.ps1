# Windows PowerShell runner equivalent to verify.sh
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:OPENBLAS_NUM_THREADS = '1'

$scripts = @(
  'verify_ucsh_theory.py',
  'verify_curvature.py',
  'verify_dynamic.py',
  'verify_lorentzian.py',
  'verify_form_factors.py',
  'verify_obstruction.py',
  'verify_covariant.py',
  'verify_extension.py',
  'verify_scattering.py',
  'verify_continuum.py',
  'verify_mixing.py',
  'verify_gauge_mixing.py',
  'verify_unitarity_bounds.py',
  'verify_multichannel_smatrix.py',
  'verify_spectral_causality.py',
  'verify_uv_completion.py',
  'verify_su3_gauge_mixing.py',
  'verify_sm_gauge_product.py',
  'verify_sm_rg_running.py',
  'verify_sm_thresholds.py',
  'verify_higgs_stability.py',
  'verify_anisotropic_gravity.py',
  'verify_ucsh_z3_proofs.py'
)

foreach ($s in $scripts) {
  Write-Host "=== $s ===" -ForegroundColor Cyan
  python $s
  if ($LASTEXITCODE -ne 0) {
    throw "Verification failed in $s (exit code $LASTEXITCODE)"
  }
}

Write-Host "ALL $($scripts.Count) PYTHON & Z3 VERIFICATION SUITES PASSED." -ForegroundColor Green
