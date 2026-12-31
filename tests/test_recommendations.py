"""Tests for decision_support.recommendations — ISO 13374 Block 6."""

import re

import pytest
from test_bearing_specificity import BEARING_MAINTENANCE

from predictive_maintenance_mcp.decision_support.recommendations import (
    ACTION_CLASSES,
    VALID_FAULT_TYPES,
    ZONE_ENTRIES,
    generate_recommendations,
    recommendation_entries,
)

#: The exact entry of each bearing fault type: it withholds an action.
BEARING_ENTRIES = {
    fault: f"Bearing {element}: no maintenance action from this tool. Plan bearing "
    f"work only from the inspection or other evidence that establishes the fault "
    f"and its extent."
    for fault, element in (
        ("outer_race", "outer race"),
        ("inner_race", "inner race"),
        ("ball", "rolling element"),
        ("cage", "cage"),
    )
}

#: What the zone C and D actions end with: the server does not decide.
DECIDED_BY = (
    "The person responsible for the machine decides, with operating context this "
    "server does not have, such as the machine's duty and history."
)

#: The approved entry of each ISO 20816-3 zone: action, urgency, description,
#: class and basis. Written out here, not read from the table under test.
APPROVED_ZONES = {
    "A": (
        "Continue regular vibration monitoring.",
        "low",
        "Vibration is in Zone A (Good) under ISO 20816-3. The zone describes the "
        "overall vibration level only.",
        "evidence_acquisition",
        "ISO 20816-3, zone A",
    ),
    "B": (
        "Continue regular vibration monitoring.",
        "low",
        "Vibration is in Zone B (Acceptable) under ISO 20816-3, acceptable for "
        "unrestricted long-term operation. The zone describes the overall vibration "
        "level only.",
        "evidence_acquisition",
        "ISO 20816-3, zone B",
    ),
    "C": (
        "An inspection of the machine should be planned to find the source of the "
        f"vibration. This reading sets no deadline. {DECIDED_BY}",
        "high",
        "Vibration is in Zone C (Unsatisfactory) under ISO 20816-3, unsatisfactory "
        "for long-term operation.",
        "maintenance_recommendation",
        "ISO 20816-3, zone C",
    ),
    "D": (
        "Stopping the machine for inspection should be decided promptly. "
        f"{DECIDED_BY}",
        "critical",
        "Vibration is in Zone D (Unacceptable) under ISO 20816-3. This entry raises "
        "a decision; it is not an instruction to stop the machine.",
        "operational_decision",
        "ISO 20816-3, zone D",
    ),
}

#: A calendar limit: one reading gives no basis for one.
TIME_LIMIT = re.compile(
    r"\bwithin\b|\bnext planned\b|\b(?:by|before) the next\b"
    r"|\b(?:\d+|one|two|three|four|a|an)\s+(?:hour|day|week|month)s?\b",
    re.IGNORECASE,
)

#: Stopping or replacing: only an operational decision may raise it.
STOP_OR_REPLACE = re.compile(
    r"\bstop\w*\b|\bshut\s?down\b|\breplac\w*\b", re.IGNORECASE
)


class TestGenerateRecommendations:
    """Tests for the rule-based recommendation engine."""

    def test_zone_a_recommendations(self):
        """Zone A should produce a single low-urgency recommendation."""
        recs = generate_recommendations("A")

        assert len(recs) == 1
        assert recs[0]["urgency"] == "low"
        assert "monitoring" in recs[0]["action"].lower()

    @pytest.mark.parametrize("zone", sorted(APPROVED_ZONES))
    def test_each_zone_returns_its_approved_entry_and_nothing_else(self, zone):
        """The caller sees the approved action, urgency and description. The
        class and the basis stay internal: the public fields do not change."""
        action, urgency, description, _, _ = APPROVED_ZONES[zone]
        expected = [{"action": action, "urgency": urgency, "description": description}]

        assert generate_recommendations(zone) == expected
        assert generate_recommendations(zone.lower()) == expected

    def test_with_fault_types(self):
        """Fault types should add bearing-specific recommendations."""
        recs = generate_recommendations(
            "C",
            fault_types=["outer_race", "misalignment"],
        )

        # 1 zone rec + 2 fault recs
        assert len(recs) == 3
        actions = [r["action"] for r in recs]
        assert any("bearing" in a.lower() for a in actions)
        assert any("align" in a.lower() for a in actions)

    def test_confidence_parameter_removed(self):
        """The engine must not accept a caller-dictated confidence."""
        with pytest.raises(TypeError):
            generate_recommendations("C", fault_types=["outer_race"], confidence=0.85)

    def test_no_confidence_in_output_text(self):
        """Recommendation text must not echo any confidence figure."""
        recs = generate_recommendations("C", fault_types=["outer_race"])
        for rec in recs:
            assert "confidence" not in rec["description"].lower()
            assert "confidence" not in rec["action"].lower()

    def test_unknown_zone_fallback(self):
        """Unknown zone should return a fallback recommendation."""
        recs = generate_recommendations("X")

        assert len(recs) == 1
        assert recs[0]["urgency"] == "medium"
        assert "review" in recs[0]["action"].lower()

    def test_empty_fault_types(self):
        """Empty fault_types list should not add extra recommendations."""
        recs = generate_recommendations("B", fault_types=[])
        assert len(recs) == 1
        assert recs[0]["urgency"] == "low"

    def test_unknown_fault_type_raises_listing_vocabulary(self):
        """U9: unknown fault types raise (the old silent drop hid typos);
        the message names the full canonical vocabulary."""
        with pytest.raises(ValueError) as exc:
            generate_recommendations("C", fault_types=["BPFO"])
        msg = str(exc.value)
        assert "BPFO" in msg
        assert "outer_race" in msg and "looseness" in msg

    @pytest.mark.parametrize("spelling", [str.lower, str.upper])
    @pytest.mark.parametrize("zone", ["A", "B", "C", "D", "X"])
    @pytest.mark.parametrize("fault", sorted(BEARING_ENTRIES))
    def test_a_bearing_fault_type_returns_no_maintenance_action(
        self, fault, zone, spelling
    ):
        """No zone and no spelling turns an unverified bearing fault type into
        work on the bearing; the zone's own entry comes first, unchanged. The
        entry asks for no action, so its urgency is low in every zone: the
        zone's urgency stays on the zone's entry."""
        zone_only = generate_recommendations(zone)
        recs = generate_recommendations(zone, fault_types=[spelling(fault)])

        assert recs[:1] == zone_only
        assert [(r["action"], r["urgency"]) for r in recs[1:]] == [
            (BEARING_ENTRIES[fault], "low")
        ]
        assert not BEARING_MAINTENANCE.search(recs[1]["action"])

    def test_caller_supplied_fault_is_not_called_detected(self):
        """The description says the fault type came from the caller and is not
        verified, never that it was detected."""
        recs = generate_recommendations("B", fault_types=["outer_race"])

        assert [(r["action"], r["urgency"]) for r in recs] == [
            (APPROVED_ZONES["B"][0], "low"),
            (BEARING_ENTRIES["outer_race"], "low"),
        ]
        assert recs[1]["description"] == (
            "Fault type supplied by the caller (outer_race); this tool does not "
            "verify it."
        )
        assert not any("detected" in r["description"].lower() for r in recs)

    def test_zone_d_keeps_its_zone_action_with_a_caller_supplied_fault(self):
        recs = generate_recommendations("D", fault_types=["inner_race"])

        assert recs[0]["action"] == APPROVED_ZONES["D"][0]
        assert recs[0]["urgency"] == "critical"
        assert recs[1]["action"] == BEARING_ENTRIES["inner_race"]

    @pytest.mark.parametrize("zone", sorted(APPROVED_ZONES))
    @pytest.mark.parametrize("fault", ["misalignment", "unbalance", "looseness"])
    def test_a_machine_fault_keeps_the_urgency_of_the_zone(self, fault, zone):
        """The caller states this fault as established, so its action is as
        urgent as the zone."""
        recs = generate_recommendations(zone, fault_types=[fault])

        assert [r["urgency"] for r in recs] == [APPROVED_ZONES[zone][1]] * 2

    def test_vocabulary_covers_canonical_bearing_faults(self):
        """VALID_FAULT_TYPES includes every canonical bearing fault."""
        from predictive_maintenance_mcp.diagnostics.bearing_analyzer import (
            FAULT_TYPE_CANONICAL,
        )

        assert set(FAULT_TYPE_CANONICAL.values()) <= set(VALID_FAULT_TYPES)


class TestActionClasses:
    """Every entry of the table has one class, and only an operational decision
    may raise a stop. No entry sets a time limit from one reading, and an
    urgency that comes from the zone says so."""

    @staticmethod
    def _entries():
        """Every entry the table can return, with the zone it was asked for."""
        return [
            (zone, entry)
            for zone in ("A", "B", "C", "D", "X")
            for entry in recommendation_entries(zone, list(VALID_FAULT_TYPES))
        ]

    def test_the_table_holds_the_four_zones(self):
        assert sorted(ZONE_ENTRIES) == ["A", "B", "C", "D"]

    @pytest.mark.parametrize("zone", sorted(APPROVED_ZONES))
    def test_each_zone_entry_has_its_approved_class_and_basis(self, zone):
        entry = ZONE_ENTRIES[zone]

        assert (
            entry.action,
            entry.urgency,
            entry.description,
            entry.action_class,
            entry.urgency_basis,
        ) == APPROVED_ZONES[zone]

    @pytest.mark.parametrize("zone", ["A", "B", "C", "D", "X"])
    def test_the_caller_entries_have_their_class_and_basis(self, zone):
        """A withheld bearing action is an evidence step with no urgency basis;
        a machine fault the caller states is a maintenance recommendation on
        the zone's basis, or on none when the zone is unknown."""
        zone_basis = f"ISO 20816-3, zone {zone}" if zone != "X" else None
        entries = recommendation_entries(zone, list(VALID_FAULT_TYPES))[1:]

        assert {
            fault: (entry.action_class, entry.urgency_basis)
            for fault, entry in zip(VALID_FAULT_TYPES, entries, strict=True)
        } == {
            **{fault: ("evidence_acquisition", None) for fault in BEARING_ENTRIES},
            **{
                fault: ("maintenance_recommendation", zone_basis)
                for fault in ("misalignment", "unbalance", "looseness")
            },
        }

    def test_an_unknown_zone_is_an_evidence_step_without_a_basis(self):
        (entry,) = recommendation_entries("X")

        assert (entry.action_class, entry.urgency_basis) == (
            "evidence_acquisition",
            None,
        )

    def test_every_entry_has_one_known_class(self):
        for zone, entry in self._entries():
            assert entry.action_class in ACTION_CLASSES, (zone, entry)

    def test_only_an_operational_decision_raises_a_stop(self):
        raised = {
            entry.action_class
            for _, entry in self._entries()
            if STOP_OR_REPLACE.search(f"{entry.action} {entry.description}")
        }

        assert raised == {"operational_decision"}

    def test_an_operational_decision_says_who_decides(self):
        operational = [
            entry
            for _, entry in self._entries()
            if entry.action_class == "operational_decision"
        ]

        assert operational
        for entry in operational:
            assert entry.action.endswith(DECIDED_BY)
            assert "it is not an instruction to stop the machine" in entry.description

    def test_no_entry_sets_a_time_limit(self):
        for zone, entry in self._entries():
            text = f"{entry.action} {entry.description}"
            assert not TIME_LIMIT.search(text), (zone, text)

    @pytest.mark.parametrize(
        "text",
        [
            "Plan maintenance within 2 weeks",
            "Plan corrective maintenance within two weeks.",
            "Schedule maintenance within next planned shutdown.",
            "Inspect in 3 days.",
            "Repair before the next start.",
        ],
    )
    def test_the_time_limit_pattern_sees_a_deadline(self, text):
        assert TIME_LIMIT.search(text)

    @pytest.mark.parametrize("zone", sorted(APPROVED_ZONES))
    def test_no_zone_action_asks_for_bearing_work(self, zone):
        assert not BEARING_MAINTENANCE.search(ZONE_ENTRIES[zone].action)


class TestToolDescription:
    """What a model reads before passing fault types to the tool."""

    def test_fault_types_are_described_as_caller_supplied_and_unverified(self):
        from predictive_maintenance_mcp.mcp_tools.decision_support_tools import (
            generate_maintenance_recommendations,
        )

        doc = " ".join((generate_maintenance_recommendations.__doc__ or "").split())

        assert "supplied by the caller" in doc
        assert "not verified by this tool" in doc
        assert "inspection" in doc
        assert (
            "must not be a type taken from an envelope indication of "
            "check_bearing_faults or diagnose_vibration"
        ) in doc
        assert "Detected fault types" not in doc
