import Std

/-!
# Cache-preserving escalation ladder

The following laws are exact for additive expected costs over Lean `Rat`.
Typical inputs are probabilities in [0,1] and nonnegative wall times.
A per-route cost is a conditional cost or conditional mean, not necessarily
an unconditional benchmark mean. The model does not predict accuracy from
parameter counts or assume that caching preserves any particular handoff.
-/
namespace EscalationLadder

def largeOnly (c₂ : Rat) : Rat := c₂

def smallFirst (p₁ c₁ c₂ δ : Rat) : Rat :=
  c₁ + (1 - p₁) * (c₂ + δ)

/-- Break-even is algebraic and does not require the probability-domain
hypotheses. Those hypotheses give the terms their latency interpretation. -/
theorem smallFirst_beats_largeOnly_iff (p₁ c₁ c₂ δ : Rat) :
    smallFirst p₁ c₁ c₂ δ < largeOnly c₂ ↔
      c₁ + (1 - p₁) * δ < p₁ * c₂ := by
  unfold smallFirst largeOnly
  grind

/-- Paper 3 §4.5 (Experiment E2): the small stage plus the weighted
handoff delta must cost less than the avoided direct large-model work.
Here `δ` is the conditional per-escalation difference from direct execution;
it may be positive (extra work) or negative (savings). In this single-cost
form, the avoided direct term is `p₁ * c₂`. -/
theorem smallFirst_with_delta_beats_largeOnly_iff (c₁ c₂ p₁ δ : Rat) :
    c₁ + (1 - p₁) * (c₂ + δ) < c₂ ↔
      c₁ + (1 - p₁) * δ < p₁ * c₂ := by
  simpa only [smallFirst, largeOnly] using smallFirst_beats_largeOnly_iff p₁ c₁ c₂ δ

/-- Paper 3 §5 (greenfield boundary): if the small tier solves nothing,
the small stage has positive cost, and handoff cannot reduce large-tier
cost, trying the small tier first cannot improve latency. -/
theorem smallFirst_zero_solve_never_beats_largeOnly (c₁ c₂ δ : Rat)
    (hc₁ : 0 < c₁) (hδ : 0 ≤ δ) :
    ¬ (c₁ + (1 - (0 : Rat)) * (c₂ + δ) < c₂) := by
  grind

/-- A sufficient obstruction, not a claim that a given sparse model has
c₂ ≤ c₁. Direct warm and small-first can also tie. -/
theorem moe_active_param_trap (p₁ c₁ c₂ δ : Rat)
    (hp : p₁ ≤ 1) (hc₂ : 0 ≤ c₂) (hδ : 0 ≤ δ) (h : c₂ ≤ c₁) :
    largeOnly c₂ ≤ smallFirst p₁ c₁ c₂ δ := by
  have he : 0 ≤ 1 - p₁ := by grind
  have hsum : 0 ≤ c₂ + δ := by grind
  have hprod : 0 ≤ (1 - p₁) * (c₂ + δ) := Rat.mul_nonneg he hsum
  unfold largeOnly smallFirst
  grind

/-- Other costs are held fixed; only the conditional escalation prefill
cost changes. For a cache-only contrast the prompt should also be fixed. -/
def replayLatency (shared e prefill : Rat) : Rat := shared + e * prefill

theorem warmHandoff_savings (shared e cold warm : Rat)
    (he : 0 < e) (h : warm < cold) :
    replayLatency shared e cold - replayLatency shared e warm = e * (cold - warm) ∧
      0 < replayLatency shared e cold - replayLatency shared e warm := by
  have hgap : 0 < cold - warm := by grind
  have hpos : 0 < e * (cold - warm) := Rat.mul_pos he hgap
  unfold replayLatency
  grind

/-- Downstream costs of the reference policy are in `shared`.
A true-positive abort changes only the small-model cost. A false-positive
abort saves the same time but incurs the specified net downstream penalty.
The penalty must be denominated in the objective's units: a lost solve is
not itself a wall-clock duration. -/
def fullSmall (shared c₁ : Rat) : Rat := shared + c₁

def earlyAbortCost (shared c₁ cAbort d tpr fpr penalty : Rat) : Rat :=
  fullSmall shared c₁ - d * tpr * (c₁ - cAbort) +
    (1 - d) * fpr * (penalty - (c₁ - cAbort))

theorem earlyAbort_beats_fullSmall_iff
    (shared c₁ cAbort d tpr fpr penalty : Rat) :
    earlyAbortCost shared c₁ cAbort d tpr fpr penalty < fullSmall shared c₁ ↔
      (1 - d) * fpr * (penalty - (c₁ - cAbort)) <
        d * tpr * (c₁ - cAbort) := by
  unfold earlyAbortCost
  grind

/-- Split the non-dead-end population into partial drafts and full passes.
The weights are unconditional shares, normally d + qPartial + qPass = 1.
The proof needs only the indicated signs, not the normalization. No false
aborts on full passes does **not** mean no false aborts on partial drafts. -/
def splitEarlyCost (shared c₁ cAbort d tpr qPartial fprPartial partialPenalty
    qPass fprPass passPenalty : Rat) : Rat :=
  fullSmall shared c₁ - d * tpr * (c₁ - cAbort) +
    qPartial * fprPartial * (partialPenalty - (c₁ - cAbort)) +
    qPass * fprPass * (passPenalty - (c₁ - cAbort))

theorem zero_fp_pass_strict_win
    (shared c₁ cAbort d tpr qPartial fprPartial partialPenalty qPass passPenalty : Rat)
    (hd : 0 < d) (ht : 0 < tpr) (hc : cAbort < c₁)
    (hq : 0 ≤ qPartial) (hf : 0 ≤ fprPartial)
    (hpen : partialPenalty ≤ c₁ - cAbort) :
    splitEarlyCost shared c₁ cAbort d tpr qPartial fprPartial partialPenalty qPass 0 passPenalty <
      fullSmall shared c₁ := by
  have hs : 0 < c₁ - cAbort := by grind
  have hdts : 0 < d * tpr * (c₁ - cAbort) := Rat.mul_pos (Rat.mul_pos hd ht) hs
  have hdiff : partialPenalty - (c₁ - cAbort) ≤ 0 := by grind
  have hpp : qPartial * fprPartial * (partialPenalty - (c₁ - cAbort)) ≤ 0 :=
    by simpa using Rat.mul_le_mul_of_nonneg_left hdiff (Rat.mul_nonneg hq hf)
  unfold splitEarlyCost
  grind

def cleanAccuracy (a₀ : Rat) : Rat := a₀

def alwaysStubAccuracy (a₀ qPart gain qDead primeLoss : Rat) : Rat :=
  a₀ + qPart * gain - qDead * primeLoss

def selectiveAccuracy (a₀ qPart gain : Rat) : Rat := a₀ + qPart * gain

/-- Assumes positive transfer on partial drafts and negative transfer on
dead ends, relative to clean warm. This is a conditional law, not a
claim that a particular verifier or model pair satisfies those signs. -/
theorem selectivePromotion_dominates (a₀ qPart qDead gain primeLoss : Rat)
    (hqPart : 0 < qPart) (hqDead : 0 < qDead)
    (hgain : 0 < gain) (hloss : 0 < primeLoss) :
    alwaysStubAccuracy a₀ qPart gain qDead primeLoss < selectiveAccuracy a₀ qPart gain ∧
      cleanAccuracy a₀ < selectiveAccuracy a₀ qPart gain ∧
      selectiveAccuracy a₀ qPart gain - alwaysStubAccuracy a₀ qPart gain qDead primeLoss =
        qDead * primeLoss := by
  have hp : 0 < qPart * gain := Rat.mul_pos hqPart hgain
  have hd : 0 < qDead * primeLoss := Rat.mul_pos hqDead hloss
  unfold alwaysStubAccuracy selectiveAccuracy cleanAccuracy
  grind

/-! ## Rational plug-in witnesses
These use the specified displayed/rounded inputs and zero overhead. They
are decision-model instantiations, not reruns or proofs of observed Pareto
dominance. In particular D's witness is easy-tier and does not imply an
overall dense-tier wall-time win.
-/

theorem experimentC_sparse_latency_witness :
    largeOnly (5205 / 1000) < smallFirst (8 / 40) (3636 / 1000) (5205 / 1000) 0 := by
  grind [largeOnly, smallFirst]

theorem experimentD_dense_easy_latency_witness :
    smallFirst (6 / 12) (1600 / 1000) (6640 / 1000) 0 < largeOnly (6640 / 1000) := by
  apply (smallFirst_beats_largeOnly_iff _ _ _ _).2
  grind [largeOnly, smallFirst]

end EscalationLadder

open EscalationLadder
#print axioms smallFirst_beats_largeOnly_iff
#print axioms smallFirst_with_delta_beats_largeOnly_iff
#print axioms smallFirst_zero_solve_never_beats_largeOnly
#print axioms moe_active_param_trap
#print axioms warmHandoff_savings
#print axioms earlyAbort_beats_fullSmall_iff
#print axioms zero_fp_pass_strict_win
#print axioms selectivePromotion_dominates
#print axioms experimentC_sparse_latency_witness
#print axioms experimentD_dense_easy_latency_witness
