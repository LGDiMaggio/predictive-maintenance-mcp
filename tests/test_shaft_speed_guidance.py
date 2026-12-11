"""The shaft-speed limit reaches the reader who passes the speed.

A shaft speed that is off by a percent or two can make other lines look like
bearing lines. The three tools that run the bearing check say so in the
descriptions a client is served, which is what an agent reads, and the
engineer's guide says so where a person decides which speed to give. Where the
text says that a measured speed removes this error, it also says that a bearing
in good condition can still show bearing lines. The texts are the approved
wordings, held here independently of the server.
"""

import pytest

from test_documented_calls import REPO_ROOT
from test_tool_contracts import build_server, list_public_tools

SERVED = {
    "check_bearing_faults": (
        "rpm: Shaft speed in RPM, positive and finite: the speed measured during the "
        "recording, not the nameplate value, and never estimated. A speed that is off "
        "by a percent or two can make other lines, such as shaft or supply harmonics, "
        "look like bearing lines. If the speed was not measured, say so with any "
        "supported type. A measured speed removes this error only: a bearing in good "
        "condition can still show bearing lines."
    ),
    "diagnose_vibration": (
        "An explicit value that is zero, negative or not a finite number is refused, "
        "never replaced by a declared speed. Use the speed measured during the "
        "recording: nominal_rpm is a design speed, and a speed that is off by a "
        "percent or two can make other lines look like bearing lines. "
        "parameter_sources says where the speed came from. If it was not measured, say "
        "so with any supported bearing type. A measured speed removes this error only: "
        "a bearing in good condition can still show bearing lines."
    ),
    "generate_diagnostic_report": (
        "rpm: Machine operating speed in RPM, positive and finite: the speed measured "
        "during the recording, not the nameplate value. A speed that is off by a "
        "percent or two can make other lines look like bearing lines."
    ),
}
GUIDE_BULLET = (
    "- Use the speed measured during the recording, not the nameplate value. If the "
    "speed is off by a percent or two, other lines, such as shaft or supply harmonics, "
    "can look like bearing lines. A correct speed removes this error only: a healthy "
    "bearing can still show bearing lines."
)


@pytest.fixture(scope="module")
def descriptions() -> dict[str, str]:
    """Each tool's description as ``tools/list`` gives it, whitespace collapsed."""
    return {
        tool["name"]: " ".join(tool["description"].split())
        for tool in list_public_tools(build_server())
    }


@pytest.mark.parametrize("tool", sorted(SERVED))
def test_a_served_description_carries_the_text(descriptions, tool):
    assert descriptions[tool].count(SERVED[tool]) == 1


def test_the_engineer_guide_carries_the_bullet():
    guide = (REPO_ROOT / "docs" / "QUICKSTART_ENGINEER.md").read_text(encoding="utf-8")
    section = guide.split("### The shaft speed and the bearing\n")[1].split("\n#")[0]
    assert section.splitlines().count(GUIDE_BULLET) == 1
