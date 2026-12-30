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

end UCSHInformation
