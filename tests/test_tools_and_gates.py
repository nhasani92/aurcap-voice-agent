import pytest

from aurcap_voice import gates, tools


@pytest.mark.parametrize("spoken,expected", [
    ("Kukatpally", "HYD-KKP"), ("kukatpalli", "HYD-KKP"), ("KPHB", "HYD-KKP"),
    ("కూకట్‌పల్లి", "HYD-KKP"), ("कूकटपल्ली", "HYD-KKP"), ("gachi bowli", "HYD-GCB"),
    ("Hitec City", "HYD-MDP"), ("सिकंदराबाद", "HYD-SEC"), ("old city", "HYD-CHM"), ("L.B. Nagar", "HYD-LBN"),
])
def test_resolve_location_three_languages(spoken, expected):
    r = tools.resolve_location(spoken)
    assert r["gate"]["passed"], r
    assert r["locality_id"] == expected


@pytest.mark.parametrize("spoken", ["Mumbai", "Banjara", "the lake"])
def test_location_gate_refuses_to_guess(spoken):
    r = tools.resolve_location(spoken)
    assert not r["gate"]["passed"]
    assert "locality_id" not in r
    assert r["gate"]["ask"].startswith("Did you mean")


def test_flood_risk_rises_with_rain():
    low = tools.get_flood_risk("HYD-KKP", 30)
    high = tools.get_flood_risk("HYD-KKP", 120)
    assert low["risk_level"] == "low"
    assert high["risk_level"] == "high"
    assert high["risk_score"] > low["risk_score"]


def test_answer_gate_blocks_low_quality_data(monkeypatch):
    monkeypatch.setitem(tools.LOCALITIES["HYD-CHM"], "data_quality", 0.6)
    r = tools.get_flood_risk("HYD-CHM", 90)
    assert not r["gate"]["passed"]


def test_unknown_locality_needs_resolve_first():
    assert "error" in tools.get_heat_hotspots("NOPE")


def test_heat_and_water_and_assets():
    h = tools.get_heat_hotspots("HYD-CHM")
    assert h["cooling_centres"] == ["CLC-CHM-1"]
    assert tools.get_recent_water_extent("HYD-KKP")["water_extent_ha_last_30d"] > 0
    a = tools.get_ward_assets("HYD-KKP", "pump")
    assert a["available"] == 2


def test_slots_gate_asks_for_missing():
    r = tools.create_work_order_draft(locality_id="HYD-KKP", asset_type="pump")
    assert r["status"] == "need_more_info"
    assert set(r["gate"]["missing"]) == {"count", "reason"}


def test_not_enough_assets():
    r = tools.create_work_order_draft("HYD-KKP", "pump", 5, "waterlogging")
    assert r["status"] == "not_enough_assets" and r["available"] == 2


def test_two_step_confirmation_then_dispatch():
    d = tools.create_work_order_draft("HYD-KKP", "pump", 2, "80 mm rain forecast tonight")
    did = d["draft"]["id"]
    assert "tap_token" not in d["draft"]  # the model never sees the on-screen token
    assert tools.confirm_work_order(did, True)["status"] == "awaiting_confirmation"  # voice alone is not enough
    token = tools.WORK_ORDERS[did]["tap_token"]
    assert tools.tap_confirm(did, "wrong")["error"]
    assert tools.tap_confirm(did, token)["status"] == "dispatched"
    assert any(e["event"] == "dispatched" for e in tools.AUDIT_LOG)


def test_tap_alone_does_not_dispatch():
    did = tools.create_work_order_draft("HYD-LBN", "pump", 1, "standing water")["draft"]["id"]
    assert tools.tap_confirm(did, tools.WORK_ORDERS[did]["tap_token"])["status"] == "awaiting_confirmation"


def test_spoken_no_cancels():
    did = tools.create_work_order_draft("HYD-LBN", "pump", 1, "standing water")["draft"]["id"]
    assert tools.confirm_work_order(did, False)["status"] == "cancelled"


def test_severity_gate_needs_supervisor(monkeypatch):
    extra = [{"id": f"PMP-X{i}", "locality": "HYD-MLK", "type": "pump", "status": "available"} for i in range(3)]
    monkeypatch.setattr(tools, "ASSETS", tools.ASSETS + extra)
    d = tools.create_work_order_draft("HYD-MLK", "pump", 3, "flooding")
    assert d["severity_gate"]["needs_supervisor"]
    did = d["draft"]["id"]
    tools.confirm_work_order(did, True)
    assert tools.tap_confirm(did, tools.WORK_ORDERS[did]["tap_token"])["status"] == "awaiting_supervisor"
    assert tools.supervisor_approve(did)["status"] == "dispatched"


def test_declarations_match_tools():
    names = {d.name for d in tools.function_declarations()}
    assert names == set(tools.TOOLS)
    assert len(names) == 7


def test_gate_thresholds():
    assert gates.LOCATION_MIN == 0.85 and gates.ANSWER_MIN == 0.75
