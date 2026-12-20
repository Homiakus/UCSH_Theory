import Lean

/- UCSH 4.8. Algebraic lemmas only. No spectral or physical postulates. -/
namespace UCSHTheory

-- Reconstruct a state from a split surjection and its complementary part.
theorem split_reconstruct {F K : Type} (p : F → K) (j : K → F)
    (sub add : F → F → F) (cancel : ∀ x y, add y (sub x y) = x) (x : F) :
    add (j (p x)) (sub x (j (p x))) = x :=
  cancel x (j (p x))

theorem projector_idempotent {F K : Type} (p : F → K) (j : K → F)
    (h : ∀ y, p (j y) = y) (x : F) :
    j (p (j (p x))) = j (p x) :=
  congrArg j (h (p x))

theorem kernel_trivial_of_injective {F K : Type} (p : F → K)
    (h : ∀ x y, p x = p y → x = y) (x zero : F)
    (hx : p x = p zero) : x = zero := h x zero hx

-- Conjugation distributes over a product for an associative operation
-- and an involutive element. No commutativity hypothesis.
theorem conjugate_product {A : Type} (m : A → A → A) (e x y : A)
    (assoc : ∀ a b c, m (m a b) c = m a (m b c))
    (inv : ∀ a, m e (m e a) = a) :
    m (m (m e x) e) (m (m e y) e) = m (m e (m x y)) e := by
  simp only [assoc, inv]

theorem flow_slope (g c : Int) (h : 3*g = 5*c) (hc : c > 0) :
    6*g - 5*c > 0 := by omega

structure FermionMultiplet where
  chirality : Int     -- +1 для левых (L), -1 для правых (R)
  multiplicity : Int  -- размерность представления SU(3)_C × SU(2)_L
  su2Doublet : Int    -- 1 если SU(2)_L дублет, 0 если синглет (с учетом цвета)
  su3Triplet : Int    -- кратность в фундаментальном триплете SU(3)_C
  y3 : Int            -- утроенный гиперзаряд 3 * Y

def l_L : FermionMultiplet := { chirality :=  1, multiplicity := 2, su2Doublet := 1, su3Triplet := 0, y3 := -3 }
def e_R : FermionMultiplet := { chirality := -1, multiplicity := 1, su2Doublet := 0, su3Triplet := 0, y3 := -6 }
def nu_R : FermionMultiplet := { chirality := -1, multiplicity := 1, su2Doublet := 0, su3Triplet := 0, y3 :=  0 }
def q_L : FermionMultiplet := { chirality :=  1, multiplicity := 6, su2Doublet := 3, su3Triplet := 2, y3 :=  1 }
def u_R : FermionMultiplet := { chirality := -1, multiplicity := 3, su2Doublet := 0, su3Triplet := 1, y3 :=  4 }
def d_R : FermionMultiplet := { chirality := -1, multiplicity := 3, su2Doublet := 0, su3Triplet := 1, y3 := -2 }

def smGeneration : List FermionMultiplet := [l_L, e_R, nu_R, q_L, u_R, d_R]

/-- 1. Смешанная гравитационно-абелева аномалия `[Grav]^2 U(1)_Y ~ Tr(γ_F Y_3)` -/
def gravitationalU1Anomaly (gen : List FermionMultiplet) : Int :=
  gen.foldl (fun acc f => acc + f.chirality * f.multiplicity * f.y3) 0

/-- 2. Кубическая абелева аномалия `[U(1)_Y]^3 ~ Tr(γ_F Y_3^3)` -/
def cubicU1Anomaly (gen : List FermionMultiplet) : Int :=
  gen.foldl (fun acc f => acc + f.chirality * f.multiplicity * (f.y3 * f.y3 * f.y3)) 0

/-- 3. Неабелева смешанная электрослабая аномалия `[SU(2)_L]^2 U(1)_Y ~ Tr_{SU(2)}(γ_F Y_3)` -/
def su2MixedAnomaly (gen : List FermionMultiplet) : Int :=
  gen.foldl (fun acc f => acc + f.chirality * f.su2Doublet * f.y3) 0

/-- 4. Неабелева смешанная хромодинамическая аномалия `[SU(3)_C]^2 U(1)_Y ~ Tr_{SU(3)}(γ_F Y_3)` -/
def su3MixedAnomaly (gen : List FermionMultiplet) : Int :=
  gen.foldl (fun acc f => acc + f.chirality * f.su3Triplet * f.y3) 0

/-- 5. Полное число киральных дублетов `SU(2)_L` для проверки глобальной `Z_2`-аномалии Виттена `π_4(SU(2)) = Z_2` -/
def totalSU2Doublets (gen : List FermionMultiplet) : Int :=
  gen.foldl (fun acc f => acc + f.su2Doublet) 0

theorem one_generation_charge_sums :
    gravitationalU1Anomaly smGeneration = 0 ∧
    cubicU1Anomaly smGeneration = 0 ∧
    su2MixedAnomaly smGeneration = 0 ∧
    su3MixedAnomaly smGeneration = 0 ∧
    (totalSU2Doublets smGeneration) % 2 = 0 := by
  decide
theorem conditional_expanded_mass_identity (S_sq S_sumC sumC_sq sumCSq : Int)
    (h_zero_sum : S_sumC = 0)
    (h_zero_sum_sq : sumC_sq = 0)
    (h_parseval : sumCSq = 3 * S_sq) :
    3 * (3 * S_sq + 2 * S_sumC + sumCSq) =
    2 * (9 * S_sq + 6 * S_sumC + sumC_sq) := by
  omega

-- Integer coefficient numerators after clearing the factor 1/2.
def twiceFiltered (j a : Int) : Int := 2*a - j*a

theorem volume_cancel (a : Int) : twiceFiltered 2 a = 0 := by
  unfold twiceFiltered
  omega

theorem curvature_half (a : Int) : twiceFiltered 1 a = a := by
  unfold twiceFiltered
  omega

-- v stands for the mass-squared times the leading heat coefficient.
theorem shifted_coefficient (a v : Int) :
    twiceFiltered 1 (a-v) = twiceFiltered 1 a - v := by
  rw [curvature_half, curvature_half]

theorem shift_obstruction (a v : Int) (hv : v ≠ 0) :
    twiceFiltered 1 (a-v) ≠ twiceFiltered 1 a := by
  rw [shifted_coefficient]
  omega

-- Coefficients in units of 1/4 per spin component. The variables
-- denote already evaluated terms, not derivatives or integrals.
theorem moving_difference (base deriv hsq : Int) :
    (base + 2*deriv + hsq) - (base + 2*deriv + 4*hsq) = -3*hsq := by
  omega

theorem equal_coefficients_require_static (base deriv hsq : Int)
    (h : base + 2*deriv + hsq = base + 2*deriv + 4*hsq) :
    hsq = 0 := by omega

-- Three times the decomposition in the Euler and Weyl invariants.
theorem fourth_decomposition (scalarSq ricSq riemSq : Int) :
    3*(5*scalarSq - 8*ricSq - 7*riemSq) =
    33*(riemSq - 4*ricSq + scalarSq) -
    18*(3*riemSq - 6*ricSq + scalarSq) := by omega

-- Coefficients of twice the quadratic polynomial. The moment equations
-- use factorial integrals as inputs, not a formalization of integration.
theorem quadratic_profile_iff (a b c : Int) :
    (a + 2*b + 6*c = 0 ∧ a + b + 2*c = 1 ∧ a = 0) ↔
    (a = 0 ∧ b = 3 ∧ c = -1) := by omega

-- Twice the heat multiplier on the four powers from A0 to A6.
def profileMultiplier (j : Int) : Int := -(j*(j+2))

theorem profile_orders :
    profileMultiplier (-2) = 0 ∧ profileMultiplier (-1) = 1 ∧
    profileMultiplier 0 = 0 ∧ profileMultiplier 1 = -3 := by decide

-- Signs after clearing denominators in Section 11; the analytic
-- interchange of differentiation and summation is outside this file.
theorem reweighted_kg_numerator (n : Int) (hn : 2 ≤ n) :
    0 < 36*(n*n) - 28*n - 3 := by
  have h := Int.mul_le_mul_of_nonneg_left hn (show 0 ≤ n by omega)
  omega

theorem reweighted_kg_denominator (n : Int) (hn : 2 ≤ n) :
    0 < (2*n-3)*(2*n-1)*(2*n+1)*(2*n+3) := by
  apply Int.mul_pos
  · apply Int.mul_pos
    · apply Int.mul_pos <;> omega
    · omega
  · omega

theorem majorant_ratio (n : Int) (hn : 80 ≤ n) :
    10*((n+2)*(n+2)) < (n+1)*((n+1)*(n+1)) := by
  have a : (n+2)*(n+2) ≤ (2*(n+1))*(2*(n+1)) := by
    apply Int.mul_le_mul <;> omega
  have b := Int.mul_le_mul_of_nonneg_right (show 41 ≤ n+1 by omega)
    (show 0 ≤ (n+1)*(n+1) from Int.mul_nonneg (by omega) (by omega))
  have c : 0 < (n+1)*(n+1) := Int.mul_pos (by omega) (by omega)
  have e : (2*(n+1))*(2*(n+1)) = 4*((n+1)*(n+1)) := by
    rw [show (4:Int) = 2*2 by decide]
    ac_rfl
  rw [e] at a
  omega

-- Algebra after factoring out the common radial moment and pi/8.
theorem radial_cancellation (a b : Int) (h : a = -2*b) :
    a + 2*b = 0 := by omega

-- mu = p/q, q positive. Signs after dropping positive factors.
theorem mass_window (p q : Int) (hq : q > 0) :
    (q-p > 0 ∧ 2*q-p > 0) ↔ p < q := by omega

-- Cleared-denominator form of 1/(2*b) = slope, b = numerator/denominator.
theorem threshold_match (numerator denominator : Int)
    :
    (10*denominator = 12*numerator ↔ 5*denominator = 6*numerator) ∧
    (10*denominator = 6*numerator ↔ 5*denominator = 3*numerator) := by omega

-- Twice the timelike trace-source weight with the wrong projector.
theorem trace_counterexample : (2: Int)*3 - 3*3 = -3 := by decide

-- Twice the norm after null conservation, for integer amplitudes.
theorem null_source_nonnegative (d f e : Int) :
    0 ≤ (d-f)*(d-f) + 4*(e*e) := by
  have sq (x : Int) : 0 ≤ x*x := by
    by_cases h : 0 ≤ x
    · exact Int.mul_nonneg h h
    · have hn : 0 ≤ -x := by omega
      have hx := Int.mul_nonneg hn hn
      simpa only [Int.neg_mul, Int.mul_neg, Int.neg_neg] using hx
  have a := sq (d-f)
  have b := sq e
  omega

-- Threshold sign after clearing the strictly positive denominator.
theorem gap_sign (massRoot robin : Int) :
    (massRoot + robin - 2*robin > 0) ↔ robin < massRoot := by omega

-- Integer numerator counterpart of the two forward sign constraints.
theorem opposite_sign_witness (a b : Int) (ha : 0 < a) (hb : 0 < b) :
    ¬ ((0 ≤ a ∧ 0 ≤ -b) ∨ (0 ≤ -a ∧ 0 ≤ b)) := by omega

-- Integer coefficients after a common positive scaling of the two weights.
theorem polarization_block_iff (a b : Int) :
    (∀ x y : Int, 0 ≤ a*x*x + b*y*y) ↔ 0 ≤ a ∧ 0 ≤ b := by
  constructor
  · intro h
    exact ⟨by simpa using h 1 0, by simpa using h 0 1⟩
  · rintro ⟨ha, hb⟩ x y
    have sq (z : Int) : 0 ≤ z*z := by
      by_cases hz : 0 ≤ z
      · exact Int.mul_nonneg hz hz
      · have hn : 0 ≤ -z := by omega
        simpa only [Int.neg_mul, Int.mul_neg, Int.neg_neg] using Int.mul_nonneg hn hn
    rw [Int.mul_assoc, Int.mul_assoc b]
    exact Int.add_nonneg (Int.mul_nonneg ha (sq x)) (Int.mul_nonneg hb (sq y))

end UCSHTheory
