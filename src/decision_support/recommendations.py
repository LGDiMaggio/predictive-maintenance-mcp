"""
ISO 13374 Block 6 — Decision Support: Maintenance Recommendations.

Rule-based recommendation engine for vibration-based maintenance decisions.

The fault types are supplied by the caller and are not verified here: they
may stand for faults established independently (for example by inspection)
or for scenarios the caller asks about. No server surface passes a bearing
type inferred from envelope evidence to this table (the advisory takes its
bearing actions from the bearing check's claim instead).

``ZONE_ENTRIES`` is the one table of zone actions. No entry sets a calendar
limit, because one reading gives no basis for one, and no entry tells anyone
to stop a machine: zone D raises that decision and says who takes it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..diagnostics.bearing_analyzer import FAULT_TYPE_CANONICAL
from ..diagnostics.bearing_claims import CLAIM_SENTENCES

#: What an entry asks for. Exactly one class per entry: collect or check
#: evidence, plan an inspection the evidence justifies, or put a decision
#: (such as a stop) to the person responsible for the machine.
ACTION_CLASSES: tuple[str, ...] = (
    "evidence_acquisition",
    "maintenance_recommendation",
    "operational_decision",
)


@dataclass(frozen=True)
class Recommendation:
    """One recommendation, with the class and the basis callers do not see.

    Attributes:
        action: What to do, complete on its own: some surfaces show only this.
        urgency: "low", "medium", "high" or "critical".
        description: Why, in one or two sentences.
        action_class: One of ``ACTION_CLASSES``.
        urgency_basis: What the urgency rests on, or None when the urgency is
            a fixed value and no standard or refusal stands behind it.
    """

    action: str
    urgency: str
    description: str
    action_class: str
    urgency_basis: Optional[str] = None


#: Ends the zone C and D actions: the decision needs what the server lacks.
_DECIDED_BY = (
    "The person responsible for the machine decides, with operating context this "
    "server does not have, such as the machine's duty and history."
)

#: The one entry of each ISO 20816-3 zone, read by every surface.
ZONE_ENTRIES: dict[str, Recommendation] = {
    "A": Recommendation(
        action="Continue regular vibration monitoring.",
        urgency="low",
        description=(
            "Vibration is in Zone A (Good) under ISO 20816-3. The zone describes "
            "the overall vibration level only."
        ),
        action_class="evidence_acquisition",
        urgency_basis="ISO 20816-3, zone A",
    ),
    "B": Recommendation(
        action="Continue regular vibration monitoring.",
        urgency="low",
        description=(
            "Vibration is in Zone B (Acceptable) under ISO 20816-3, acceptable for "
            "unrestricted long-term operation. The zone describes the overall "
            "vibration level only."
        ),
        action_class="evidence_acquisition",
        urgency_basis="ISO 20816-3, zone B",
    ),
    "C": Recommendation(
        action=(
            "An inspection of the machine should be planned to find the source of "
            f"the vibration. This reading sets no deadline. {_DECIDED_BY}"
        ),
        urgency="high",
        description=(
            "Vibration is in Zone C (Unsatisfactory) under ISO 20816-3, "
            "unsatisfactory for long-term operation."
        ),
        action_class="maintenance_recommendation",
        urgency_basis="ISO 20816-3, zone C",
    ),
    "D": Recommendation(
        action=(
            "Stopping the machine for inspection should be decided promptly. "
            f"{_DECIDED_BY}"
        ),
        urgency="critical",
        description=(
            "Vibration is in Zone D (Unacceptable) under ISO 20816-3. This entry "
            "raises a decision; it is not an instruction to stop the machine."
        ),
        action_class="operational_decision",
        urgency_basis="ISO 20816-3, zone D",
    ),
}

_NO_BEARING_ACTION = (
    "no maintenance action from this tool. Plan bearing work only from the "
    "inspection or other evidence that establishes the fault and its extent."
)

# Mapping from fault type keyword to specific maintenance advice. Bearing
# keys are the canonical fault vocabulary (bearing_analyzer
# FAULT_TYPE_CANONICAL values) and withhold an action, because nothing here
# verifies the fault type; the rest are machine-level faults.
_FAULT_RECOMMENDATIONS: dict[str, str] = {
    "outer_race": f"Bearing outer race: {_NO_BEARING_ACTION}",
    "inner_race": f"Bearing inner race: {_NO_BEARING_ACTION}",
    "ball": f"Bearing rolling element: {_NO_BEARING_ACTION}",
    "cage": f"Bearing cage: {_NO_BEARING_ACTION}",
    "misalignment": "Realign coupling, check foundation bolts",
    "unbalance": "Balance rotor, check for deposit buildup",
    "looseness": "Tighten foundation bolts, inspect mounting",
}

# The bearing part of the vocabulary MUST mirror the canonical fault types
# produced by check_bearing_faults / diagnose_vibration.
assert set(FAULT_TYPE_CANONICAL.values()) <= set(
    _FAULT_RECOMMENDATIONS
), "recommendation vocabulary out of sync with FAULT_TYPE_CANONICAL"

#: Closed fault-type vocabulary accepted by generate_recommendations.
VALID_FAULT_TYPES: tuple[str, ...] = tuple(sorted(_FAULT_RECOMMENDATIONS))

_BEARING_FAULT_TYPES = frozenset(FAULT_TYPE_CANONICAL.values())


def _zone_entry(severity_zone: str) -> Recommendation:
    """The table entry of a zone, or a manual review for an unknown one."""
    entry = ZONE_ENTRIES.get(severity_zone.upper())
    if entry is not None:
        return entry
    return Recommendation(
        action="Review vibration data manually",
        urgency="medium",
        description=(
            f"Unknown severity zone '{severity_zone}'. "
            "Manual review of vibration data is recommended."
        ),
        action_class="evidence_acquisition",
    )


def _caller_fault_entry(fault: str, zone_entry: Recommendation) -> Recommendation:
    """The entry of a fault type the caller supplied.

    A bearing entry withholds an action, so it has no urgency of its own. A
    machine fault, which the caller states as established, takes the zone's.
    """
    key = fault.lower()
    withheld = key in _BEARING_FAULT_TYPES
    return Recommendation(
        action=_FAULT_RECOMMENDATIONS[key],
        urgency="low" if withheld else zone_entry.urgency,
        description=CLAIM_SENTENCES["caller_fault_type"].format(fault=fault),
        action_class=(
            "evidence_acquisition" if withheld else "maintenance_recommendation"
        ),
        urgency_basis=None if withheld else zone_entry.urgency_basis,
    )


def recommendation_entries(
    severity_zone: str,
    fault_types: list[str] | None = None,
) -> list[Recommendation]:
    """The recommendations with their class and basis, zone entry first.

    Args:
        severity_zone: ISO 20816-3 zone letter, in either case.
        fault_types: Caller-supplied fault keywords from ``VALID_FAULT_TYPES``.

    Returns:
        The zone's entry, then one entry per fault type, in the given order.

    Raises:
        ValueError: If any fault type is outside ``VALID_FAULT_TYPES``.
    """
    unknown = [f for f in fault_types or () if f.lower() not in _FAULT_RECOMMENDATIONS]
    if unknown:
        raise ValueError(
            f"Unknown fault type(s) {unknown} — allowed values: "
            f"{list(VALID_FAULT_TYPES)}. Bearing acronyms map to the "
            f"canonical vocabulary as BPFO=outer_race, BPFI=inner_race, "
            f"BSF=ball, FTF=cage."
        )
    zone_entry = _zone_entry(severity_zone)
    return [
        zone_entry,
        *(_caller_fault_entry(fault, zone_entry) for fault in fault_types or ()),
    ]


def generate_recommendations(
    severity_zone: str,
    fault_types: list[str] | None = None,
) -> list[dict]:
    """Generate maintenance recommendations based on severity and faults.

    Deliberately takes no "confidence" input: a caller-supplied
    confidence number would be repeated verbatim in advisory output
    without any evidential basis.

    Args:
        severity_zone: ISO 20816-3 zone letter — ``"A"``, ``"B"``,
            ``"C"``, or ``"D"``.
        fault_types: Optional list of caller-supplied fault keywords from
            the closed vocabulary ``VALID_FAULT_TYPES`` (e.g.
            ``["outer_race", "misalignment"]``); not verified here.

    Returns:
        List of recommendation dicts, each containing ``action``,
        ``urgency``, and ``description``.

    Raises:
        ValueError: If any fault type is outside ``VALID_FAULT_TYPES`` —
            unknown values used to be dropped silently, which hid typos
            (e.g. 'BPFO' instead of 'outer_race').
    """
    return [
        {
            "action": entry.action,
            "urgency": entry.urgency,
            "description": entry.description,
        }
        for entry in recommendation_entries(severity_zone, fault_types)
    ]
