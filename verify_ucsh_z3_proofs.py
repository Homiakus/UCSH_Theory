"""SMT regression cases. SAT witnesses are expected for invalid implications."""
import ctypes as ct
import ctypes.util
import shutil
import subprocess

CASES = [
    ("positive scalar symbol", "unsat"),
    ("common shift", "unsat"),
    ("fixed charge sums", "unsat"),
    ("assumed compensation", "unsat"),
    ("positive root ratio", "unsat"),
    ("nonnegative normalized roots", "unsat"),
    ("positive fixed point cannot attract in UV", "unsat"),
    ("uncompensated variation can survive", "sat"),
    ("equal positive roots violate Koide", "sat"),
    ("isometry cannot kill a positive norm", "unsat"),
    ("old adjoint sign fails for a nonzero off-diagonal entry", "sat"),
]

SMT = """
(set-logic ALL)
(push)
(declare-const p0 Real)
(declare-const px Real)
(declare-const py Real)
(declare-const pz Real)
(declare-const cross Real)
(define-fun d_l_star_d_l () Real (+ (* p0 p0) cross (* px px) (* py py) (* pz pz)))
(define-fun d_l_d_l_star () Real (+ (* p0 p0) (- cross) (* px px) (* py py) (* pz pz)))
(define-fun wick_krein_sq () Real (/ (+ d_l_star_d_l d_l_d_l_star) 2.0))
(assert (or (not (= p0 0.0)) (not (= px 0.0)) (not (= py 0.0)) (not (= pz 0.0))))
(assert (<= wick_krein_sq 0.0))
(check-sat) 
(pop)
(push)
(declare-const h_mod Real)
(declare-const X Real)
(declare-const s Real)
(define-fun C_before () Real (- h_mod X))
(define-fun C_after () Real (- (+ h_mod s) (+ X s)))
(assert (not (= C_before C_after)))
(check-sat) 
(pop)
(push)
(declare-const N_gen Int)
(assert (> N_gen 0))
(define-fun Y_lL () Real (- 1.0))
(define-fun Y_eR () Real (- 2.0))
(define-fun Y_nuR () Real 0.0)
(define-fun Y_qL () Real (/ 1.0 3.0))
(define-fun Y_uR () Real (/ 4.0 3.0))
(define-fun Y_dR () Real (- (/ 2.0 3.0)))
(define-fun grav_anom () Real
  (* (to_real N_gen)
     (+ (* 2.0 Y_lL) (* (- 1.0) Y_eR) (* (- 1.0) Y_nuR)
        (* 6.0 Y_qL) (* (- 3.0) Y_uR) (* (- 3.0) Y_dR))))
(define-fun cubic_anom () Real
  (* (to_real N_gen)
     (+ (* 2.0 Y_lL Y_lL Y_lL)
        (* (- 1.0) Y_eR Y_eR Y_eR)
        (* (- 1.0) Y_nuR Y_nuR Y_nuR)
        (* 6.0 Y_qL Y_qL Y_qL)
        (* (- 3.0) Y_uR Y_uR Y_uR)
        (* (- 3.0) Y_dR Y_dR Y_dR))))
(define-fun su2_anom () Real (* (to_real N_gen) (+ (* 1.0 Y_lL) (* 3.0 Y_qL))))
(define-fun su3_anom () Real (* (to_real N_gen) (+ (* 2.0 Y_qL) (* (- 1.0) Y_uR) (* (- 1.0) Y_dR))))
(assert (or (not (= grav_anom 0.0))
            (not (= cubic_anom 0.0))
            (not (= su2_anom 0.0))
            (not (= su3_anom 0.0))))
(check-sat) 
(pop)
(push)
(declare-const d_eta_sq Real)
(declare-const delta_n Real)
(define-fun delta_A () Real (- delta_n))
(define-fun ward_variation () Real (- (+ d_eta_sq delta_n delta_A) d_eta_sq))
(assert (not (= ward_variation 0.0)))
(check-sat) 
(pop)
(push)
(declare-const g_star Real)
(declare-const g_crit Real)
(assert (> g_crit 0.0))
(assert (> g_star 0.0))
(define-fun r_rank () Real 4.0)
(define-fun beta_gft () Real
  (+ (* (- (- 4.0 r_rank)) g_star)
     (* (- r_rank 1.0) g_star g_star)
     (- (* (- (* 2.0 r_rank) 3.0) g_star g_crit))))
(assert (= beta_gft 0.0))
(assert (not (= (/ g_star g_crit) (/ 5.0 3.0))))
(check-sat) 
(pop)
(push)
(declare-const S Real)
(declare-const c0 Real)
(declare-const c1 Real)
(declare-const c2 Real)
(assert (not (= S 0.0)))
(assert (= (+ c0 c1 c2) 0.0))
(assert (= (+ (* c0 c0) (* c1 c1) (* c2 c2)) (* 3.0 S S)))
(define-fun x0 () Real (+ S c0))
(define-fun x1 () Real (+ S c1))
(define-fun x2 () Real (+ S c2))
(assert (and (> S 0) (>= x0 0) (>= x1 0) (>= x2 0)))
(define-fun sum_masses () Real (+ (* x0 x0) (* x1 x1) (* x2 x2)))
(define-fun sum_roots_sq () Real (* (+ x0 x1 x2) (+ x0 x1 x2)))
(assert (not (= (* 3.0 sum_masses) (* 2.0 sum_roots_sq))))
(check-sat) 
(pop)
(push)
(declare-const g Real)
(declare-const c Real)
(assert (and (> c 0) (> g 0) (= (* 3 g g) (* 5 g c)) (<= (- (* 6 g) (* 5 c)) 0)))
(check-sat)
(pop)
(push)
(declare-const dn Real)
(declare-const da Real)
(assert (not (= (+ dn da) 0)))
(check-sat)
(pop)
(push)
(declare-const r Real)
(assert (and (> r 0) (not (= (* 3 3 r r) (* 2 3 r 3 r)))))
(check-sat)
(pop)
(push)
(declare-const norm Real)
(declare-const image Real)
(assert (and (= norm image) (> norm 0) (= image 0)))
(check-sat)
(pop)
(push)
(declare-const off Real)
(assert (and (not (= off 0)) (not (= off (- off)))))
(check-sat)
(pop)
"""


def _load_z3_lib():
    found = ctypes.util.find_library("z3")
    if found:
        return ct.CDLL(found)
    try:
        import os
        import z3  # bundled z3-solver package on Windows/Linux/macOS
        z3_dir = os.path.dirname(z3.__file__)
        for name in ("libz3.dll", "libz3.so", "libz3.dylib"):
            candidate = os.path.join(z3_dir, "lib", name)
            if os.path.exists(candidate):
                return ct.CDLL(candidate)
    except ImportError:
        pass
    return ct.CDLL("libz3.so.4")


def solve():
    if shutil.which("z3"):
        return subprocess.run(["z3", "-in"], input=SMT, text=True,
                              capture_output=True, check=True, timeout=60).stdout
    lib = _load_z3_lib()
    ptr = ct.c_void_p
    lib.Z3_mk_config.restype = ptr
    lib.Z3_mk_context.argtypes = [ptr]
    lib.Z3_mk_context.restype = ptr
    lib.Z3_del_config.argtypes = lib.Z3_del_context.argtypes = [ptr]
    lib.Z3_del_config.restype = lib.Z3_del_context.restype = None
    evaluate = lib.Z3_eval_smtlib2_string
    evaluate.argtypes = [ptr, ct.c_char_p]
    evaluate.restype = ct.c_char_p
    config = lib.Z3_mk_config()
    context = lib.Z3_mk_context(config)
    try:
        return evaluate(context, SMT.encode()).decode()
    finally:
        lib.Z3_del_context(context)
        lib.Z3_del_config(config)


if __name__ == "__main__":
    results = solve().split()
    if len(results) != len(CASES):
        raise SystemExit(f"Unexpected Z3 output: {results}")
    for (name, expected), actual in zip(CASES, results):
        print(name, actual)
        if actual != expected:
            raise SystemExit(f"Expected {expected} for {name}")
