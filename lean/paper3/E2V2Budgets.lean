import EscalationLadder

namespace EscalationLadder

/- E2 v2 plug-ins, generated from receipt means rounded to microseconds.
The network/compute regime itself is not machine-verified. -/
theorem e2v2_all_draft_budget (T : Rat) :
    smallFirst (1 - (76 : Rat) / 120) T (29001633 / 1000000)
      ((13619310 / 1000000) / ((76 : Rat) / 120) - 29001633 / 1000000)
    < largeOnly (29001633 / 1000000) ↔ T < (15382323 : Rat) / 1000000 := by
  have h : (1 - (1 - (76 : Rat) / 120)) *
      (29001633 / 1000000 + ((13619310 / 1000000) / ((76 : Rat) / 120) - 29001633 / 1000000))
      = (13619310 : Rat) / 1000000 := by grind
  unfold smallFirst largeOnly
  rw [h]
  grind

#print axioms e2v2_all_draft_budget

theorem e2v2_easy_draft_budget (T : Rat) :
    smallFirst (1 - (3 : Rat) / 36) T (8563668 / 1000000)
      ((822447 / 1000000) / ((3 : Rat) / 36) - 8563668 / 1000000)
    < largeOnly (8563668 / 1000000) ↔ T < (7741221 : Rat) / 1000000 := by
  have h : (1 - (1 - (3 : Rat) / 36)) *
      (8563668 / 1000000 + ((822447 / 1000000) / ((3 : Rat) / 36) - 8563668 / 1000000))
      = (822447 : Rat) / 1000000 := by grind
  unfold smallFirst largeOnly
  rw [h]
  grind

#print axioms e2v2_easy_draft_budget

end EscalationLadder
