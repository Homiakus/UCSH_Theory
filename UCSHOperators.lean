import Mathlib.Algebra.Ring.Basic
import Mathlib.Tactic.Abel

/- The ring models algebraic operators preserving a common core.
   These identities do not construct closures or prove self-adjointness. -/
namespace UCSHOperators

variable {A : Type*} [Ring A]

theorem geometric_square (x y : A) :
    (x+y)*(x+y) = (x*x+y*y) + (x*y+y*x) := by
  simp only [add_mul, mul_add]
  abel

theorem squares_agree_iff (x y : A) :
    (x+y)*(x+y) = x*x+y*y ↔ x*y+y*x = 0 := by
  rw [geometric_square]
  constructor
  · intro h
    exact add_left_cancel (h.trans (add_zero _).symm)
  · intro h
    rw [h, add_zero]

-- z models iY. The two products can have nonzero commutators.
theorem symmetric_square (x z : A) :
    (x-z)*(x+z)+(x+z)*(x-z) = (x*x-z*z)+(x*x-z*z) := by
  simp only [add_mul, mul_add, sub_mul, mul_sub]
  abel

theorem skew_square (i y : A) (hi : i*i = -1) (hc : y*i = i*y) :
    (i*y)*(i*y) = -(y*y) := by
  rw [← mul_assoc, mul_assoc i y i, hc, ← mul_assoc i i y, hi]
  simp

theorem krein_average (i x y : A) (hi : i*i = -1) (hc : y*i = i*y) :
    (x-i*y)*(x+i*y)+(x+i*y)*(x-i*y) = (x*x+y*y)+(x*x+y*y) := by
  rw [symmetric_square, skew_square i y hi hc, sub_neg_eq_add]

-- A constant internal operator commuting with both external factors.
theorem internal_mass (d chir m : A)
    (hg : chir*chir = 1) (hd : d*chir = -(chir*d))
    (hm : m*d = d*m) (hmc : m*chir = chir*m) :
    (d+chir*m)*(d+chir*m) = d*d+m*m := by
  have sq : (chir*m)*(chir*m) = m*m := by
    rw [← mul_assoc, mul_assoc chir m chir, hmc, ← mul_assoc chir chir m,
        hg, one_mul]
  have anti : d*(chir*m)+(chir*m)*d = 0 := by
    rw [← mul_assoc d, hd, neg_mul, mul_assoc chir m d, hm,
        ← mul_assoc chir d m]
    abel
  rw [geometric_square, sq, anti, add_zero]

-- Cleared-denominator numerator of the partial fraction decomposition.
theorem residue_numerator (z pole : A) :
    (z - pole) - z = -pole := by abel

-- Infinitesimal covariance on a common algebraic core.
theorem commutator_product (j x y : A) :
    j*(x*y)-(x*y)*j = (j*x-x*j)*y+x*(j*y-y*j) := by
  simp only [mul_sub, sub_mul, mul_assoc]
  abel

-- A change of orthonormal frame cancels in the full pairing.
theorem pairing_frame_cancellation (left j q right : A) :
    (-(left*j))*q*right + left*(j*q-q*j)*right +
    left*q*(j*right) = 0 := by
  simp only [mul_sub, sub_mul, mul_assoc, neg_mul]
  abel

-- Directional derivative of a two-sided inverse, conditional on
-- the differentiated product equation.
theorem inverse_variation (z inv dz dinv : A)
    (h : inv*z = 1) (dh : dz*inv + z*dinv = 0) :
    dinv = -(inv*dz*inv) := by
  have p := congrArg (fun t => inv*t) dh
  simp only [mul_add, ← mul_assoc, h, one_mul, mul_zero] at p
  calc
    dinv = (inv*dz*inv + dinv) - inv*dz*inv := by abel
    _ = -(inv*dz*inv) := by rw [p, zero_sub]

-- The extra curvature contraction cancels without dividing by the
-- virtuality difference. Thus coincident virtualities are included.
theorem cubic_ward_cancellation (target q2 q3 x2 x3 dd cross : A)
    (h : (x2-x3)*dd = q2-q3) :
    (target + (q2-q3)*cross) - (x2-x3)*dd*cross = target := by
  rw [h]
  abel

-- Lie brackets from associative matrices, for the color action.
def bracket (x y : A) := x*y-y*x

theorem adjoint_jacobi (x y z : A) :
    bracket x (bracket y z) + bracket y (bracket z x) +
    bracket z (bracket x y) = 0 := by
  simp only [bracket, mul_sub, sub_mul, mul_assoc]
  abel

-- Denominator clearing for the benchmark at eta = sqrt b.
theorem robin_rationalization (k a : A) (comm : k*a = a*k) :
    (k-a)*(k+a) = k*k-a*a := by
  simp only [mul_add, sub_mul, comm]
  abel

-- A transverse exchange cancels a contracted contact contribution
-- if the propagator G inverts the quadratic kernel M on the current j.
theorem exchange_on_current (v m g j : A) (h : m*(g*j) = j) :
    -(v*j) + (v*m)*(g*j) = 0 := by
  rw [mul_assoc v m, h]
  abel

-- Difference identity for a pair of resolvents.
theorem resolvent_difference (a b x y : A)
    (ha : a*x = 1) (hb : y*b = 1) : a-b = a*(y-x)*b := by
  rw [mul_sub, sub_mul, ha, one_mul, mul_assoc, hb, mul_one]

-- The new channel contributes the same term to both sides.
theorem independent_cut_iff {G : Type*} [AddGroup G] (lhs rhs extra : G) :
    lhs + extra = rhs + extra ↔ lhs = rhs :=
  ⟨fun h => add_right_cancel h, fun h => congrArg (fun t => t + extra) h⟩

theorem independent_defect {G : Type*} [AddCommGroup G] (lhs rhs extra : G) :
    (lhs + extra) - (rhs + extra) = lhs - rhs := by
  abel

end UCSHOperators
