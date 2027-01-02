import Mathlib.Tactic.Ring
import Mathlib.Data.Real.Basic

/- Scalar identities only. m and q are normalized first and second
moments of sL. The trace and differentiation hypotheses are analytic. -/
namespace UCSHInformation

def dimS (m : ℝ) := 2*m
def fisher (m q : ℝ) := q-m^2
def flow (m q : ℝ) := dimS m - 2*fisher m q

theorem filterF (m : ℝ) : 1-m/2 = 1-dimS m/4 := by
  unfold dimS
  ring

theorem filterG (m q : ℝ) :
    (3*m-q)/2 = dimS m*(4-dimS m)/8 + flow m q/4 := by
  unfold flow fisher dimS
  ring

theorem entropyShift (m logH c : ℝ) :
    (m + logH + c) - (logH + c) = dimS m/2 := by
  unfold dimS
  ring

theorem samePositiveSquare (a b : ℝ) : a^2+b^2 = b^2+a^2 := by
  ring

theorem oppositeSignedSquare (a b : ℝ) : a^2-b^2 = -(b^2-a^2) := by
  ring

section Clock
variable {V : Type} (a : V → V → ℝ)

theorem exact_iff_triangle (o : V) :
    (∃ t : V → ℝ, ∀ i j, a i j = t j - t i) ↔
    (∀ i j, a o i + a i j = a o j) := by
  constructor
  · rintro ⟨t, ht⟩ i j
    rw [ht o i, ht i j, ht o j]
    ring
  · intro h
    refine ⟨a o, ?_⟩
    intro i j
    rw [← h i j]
    ring

theorem clock_offset (t u : V → ℝ)
    (ht : ∀ i j, a i j = t j - t i)
    (hu : ∀ i j, a i j = u j - u i) (o i : V) :
    t i - u i = t o - u o := by
  have h : t i - t o = u i - u o := (ht o i).symm.trans (hu o i)
  calc
    t i - u i = (t i - t o) + t o - u i := by ring
    _ = t o - u o := by rw [h]; ring

end Clock

-- Symmetric traffic and antisymmetric current on one edge.
theorem flux_split (w k : ℝ) :
    ((w+k)+(w-k))/2 = w ∧ (w+k)-(w-k) = 2*k := by
  constructor <;> ring

-- Any nonzero circulation rules out a single-valued clock on this cycle.
theorem circulation_obstruction (a b c : ℝ) (h : a+b+c ≠ 0) :
    ¬ ∃ x y z : ℝ, a = y-x ∧ b = z-y ∧ c = x-z := by
  rintro ⟨x, y, z, ha, hb, hc⟩
  apply h
  rw [ha, hb, hc]
  ring

theorem reversed_contribution (j a : ℝ) : (-j)*(-a) = j*a := by
  ring

-- Edge slide: old differences x,y become x+y,y.
-- Sum-of-squares certificates for the two local eigenvalue bounds.
theorem slide_upper (x y r : ℝ) (hr : r^2 = 3*r-1) :
    (r-1)*(r*(x^2+y^2)-((x+y)^2+y^2)) = ((r-1)*x-y)^2 := by
  calc
    _ = ((r-1)*x-y)^2 + (r^2-(3*r-1))*y^2 := by ring
    _ = _ := by rw [hr]; ring

theorem slide_reverse (x y r : ℝ) (hr : r^2 = 3*r-1) :
    (r-1)*(r*((x+y)^2+y^2)-(x^2+y^2)) = ((r-1)*(x+y)+y)^2 := by
  calc
    _ = ((r-1)*(x+y)+y)^2 + (r^2-(3*r-1))*y^2 := by ring
    _ = _ := by rw [hr]; ring

-- Abstract discrete evolution. Apply separately to each symmetry.
def evolveSym {X : Type} (step : X → X) (x : X) : Nat → X
  | 0 => x
  | Nat.succ k => step (evolveSym step x k)

theorem invariant_evolution {X : Type} (step perm : X → X) (x : X)
    (comm : ∀ y, perm (step y) = step (perm y)) (fixed : perm x = x)
    (n : Nat) : perm (evolveSym step x n) = evolveSym step x n := by
  induction n with
  | zero => exact fixed
  | succ k ih =>
    change perm (step (evolveSym step x k)) = step (evolveSym step x k)
    rw [comm, ih]

-- Copies multiply both heat trace and derivative by the same factor.
theorem copy_heat_ratio_cross (copies heat deriv : ℝ) :
    (copies * deriv) * heat = deriv * (copies * heat) := by ring

-- Scalar pieces of the energy selection argument. The affine laws are
-- hypotheses. This does not formalize integration or the continuum limit.
theorem affine_mode_cost (f : ℝ → ℝ → ℝ) (x y : ℝ)
    (hx : f x 0 = x) (hy : f 0 1 = 1)
    (h : f x y = (1-y)*f x 0 + y*f x 1)
    (g : f x 1 = (1-x)*f 0 1 + x*f 1 1) :
    f x y = x+y+(f 1 1-2)*x*y := by
  rw [h, g, hx, hy]
  ring

theorem gram_trace_bound (a b : ℝ) :
    (a+b)^2 - 4*(a*b) = (a-b)^2 := by ring

theorem pressure_factor (p x : ℝ) :
    3*(1+x)-4*((1+x)+(p-1)*x) = (3-4*p)*x-1 := by ring

theorem dilation_gap (a r s : ℝ) :
    a*r^2+a*s^2-2*a*r*s = a*(r-s)^2 := by ring

end UCSHInformation
