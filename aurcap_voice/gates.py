"""The four confidence gates. Every answer and every action passes through these."""
from dataclasses import dataclass, field

LOCATION_MIN = 0.85   # gate 1: how sure we are which place was meant
ANSWER_MIN = 0.75     # gate 2: how sure we are of the answer itself
REQUIRED_ORDER_SLOTS = ("locality_id", "asset_type", "count", "reason")  # gate 3
HIGH_SEVERITY_COUNT = 3  # gate 4: this many units or more needs a supervisor


@dataclass
class GateResult:
    passed: bool
    gate: str
    detail: str = ""
    ask: str = ""          # what the agent should say back when the gate fails
    extra: dict = field(default_factory=dict)

    def as_dict(self):
        return {"passed": self.passed, "gate": self.gate, "detail": self.detail, "ask": self.ask, **self.extra}


def location_gate(confidence: float, candidates: list[str]) -> GateResult:
    if confidence >= LOCATION_MIN:
        return GateResult(True, "location", f"confidence {confidence:.2f}")
    options = " or ".join(candidates[:2]) if candidates else "which area"
    return GateResult(False, "location", f"confidence {confidence:.2f} below {LOCATION_MIN}",
                      ask=f"Did you mean {options}?")


def answer_gate(confidence: float) -> GateResult:
    if confidence >= ANSWER_MIN:
        return GateResult(True, "answer", f"confidence {confidence:.2f}")
    return GateResult(False, "answer", f"confidence {confidence:.2f} below {ANSWER_MIN}",
                      ask="I'm not confident enough in the data for this area to answer. Shall I flag it for a GIS analyst?")


def action_slots_gate(slots: dict) -> GateResult:
    missing = [s for s in REQUIRED_ORDER_SLOTS if slots.get(s) in (None, "", 0)]
    if not missing:
        return GateResult(True, "action_slots", "all slots filled")
    words = {"locality_id": "which area", "asset_type": "what to send", "count": "how many", "reason": "why"}
    return GateResult(False, "action_slots", f"missing {missing}",
                      ask="Before I draft the order, tell me " + " and ".join(words[m] for m in missing) + ".",
                      extra={"missing": missing})


def severity_gate(count: int, flood_level: str | None) -> GateResult:
    high = count >= HIGH_SEVERITY_COUNT or flood_level == "high"
    if high:
        return GateResult(False, "severity", "high severity: needs supervisor approval",
                          ask="This is a high-severity order, so a supervisor has to approve it before dispatch.",
                          extra={"needs_supervisor": True})
    return GateResult(True, "severity", "normal severity")
