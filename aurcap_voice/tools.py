"""The seven typed GIS tools the voice agent may call.

All numbers come from aurcap_voice/data/hyderabad_demo.json, which holds DEMO values.
"""
import difflib
import json
import re
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import gates

DATA_PATH = Path(__file__).parent / "data" / "hyderabad_demo.json"
_DATA = json.loads(DATA_PATH.read_text(encoding="utf-8"))
LOCALITIES = {l["id"]: l for l in _DATA["localities"]}
ASSETS = _DATA["assets"]

# Work orders live in memory for the prototype (Firestore in the full design).
WORK_ORDERS: dict[str, dict] = {}
AUDIT_LOG: list[dict] = []


def _audit(event: str, **kw):
    AUDIT_LOG.append({"at": datetime.now(timezone.utc).isoformat(), "event": event, **kw})


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower().strip()
    return re.sub(r"[^\w\s]", "", text)


def _loc(locality_id: str) -> dict | None:
    return LOCALITIES.get(locality_id)


# 1 ---------------------------------------------------------------------------
def resolve_location(place_name: str) -> dict:
    """Match a spoken place name (English, Telugu or Hindi) to a Hyderabad locality."""
    q = _norm(place_name)
    scored = []
    for loc in LOCALITIES.values():
        best = max(difflib.SequenceMatcher(None, q, _norm(a)).ratio() for a in loc["aliases"] + [loc["name"]])
        if any(_norm(a) == q for a in loc["aliases"]):
            best = 1.0
        scored.append((best, loc))
    scored.sort(key=lambda s: s[0], reverse=True)
    conf, top = scored[0]
    gate = gates.location_gate(conf, [s[1]["name"] for s in scored[:2]])
    out = {"query": place_name, "confidence": round(conf, 2), "gate": gate.as_dict(),
           "candidates": [{"locality_id": s[1]["id"], "name": s[1]["name"], "score": round(s[0], 2)} for s in scored[:3]]}
    if gate.passed:
        out.update(locality_id=top["id"], name=top["name"], lat=top["lat"], lon=top["lon"])
    _audit("resolve_location", query=place_name, confidence=out["confidence"], passed=gate.passed)
    return out


def _unknown(locality_id):
    return {"error": f"unknown locality_id {locality_id}; call resolve_location first"}


# 2 ---------------------------------------------------------------------------
def get_flood_risk(locality_id: str, rainfall_mm: float) -> dict:
    """Waterlogging risk for a locality under a given 24-hour rainfall."""
    loc = _loc(locality_id)
    if not loc:
        return _unknown(locality_id)
    excess = max(0.0, rainfall_mm - loc["drain_capacity_mm_per_day"])
    score = min(1.0, (excess / 50.0) * (0.5 + loc["low_lying_share"]))
    level = "high" if score >= 0.6 else "medium" if score >= 0.25 else "low"
    gate = gates.answer_gate(loc["data_quality"])
    _audit("get_flood_risk", locality_id=locality_id, rainfall_mm=rainfall_mm, level=level)
    return {"locality_id": locality_id, "name": loc["name"], "rainfall_mm": rainfall_mm,
            "drain_capacity_mm_per_day": loc["drain_capacity_mm_per_day"],
            "low_lying_share": loc["low_lying_share"], "risk_score": round(score, 2), "risk_level": level,
            "confidence": loc["data_quality"], "gate": gate.as_dict(), "data_note": "demo values"}


# 3 ---------------------------------------------------------------------------
def get_heat_hotspots(locality_id: str) -> dict:
    """Peak-summer land surface temperature and nearby cooling centres."""
    loc = _loc(locality_id)
    if not loc:
        return _unknown(locality_id)
    city_mean = sum(l["lst_c_may"] for l in LOCALITIES.values()) / len(LOCALITIES)
    centres = [a["id"] for a in ASSETS if a["locality"] == locality_id and a["type"] == "cooling_centre"]
    gate = gates.answer_gate(loc["data_quality"])
    _audit("get_heat_hotspots", locality_id=locality_id)
    return {"locality_id": locality_id, "name": loc["name"], "lst_c_may": loc["lst_c_may"],
            "above_city_mean_c": round(loc["lst_c_may"] - city_mean, 1), "cooling_centres": centres,
            "confidence": loc["data_quality"], "gate": gate.as_dict(), "data_note": "demo values"}


# 4 ---------------------------------------------------------------------------
def get_recent_water_extent(locality_id: str) -> dict:
    """Standing water seen in the last 30 days of imagery."""
    loc = _loc(locality_id)
    if not loc:
        return _unknown(locality_id)
    gate = gates.answer_gate(loc["data_quality"])
    _audit("get_recent_water_extent", locality_id=locality_id)
    return {"locality_id": locality_id, "name": loc["name"], "water_extent_ha_last_30d": loc["water_extent_ha_last_30d"],
            "confidence": loc["data_quality"], "gate": gate.as_dict(), "data_note": "demo values"}


# 5 ---------------------------------------------------------------------------
def get_ward_assets(locality_id: str, asset_type: str = "") -> dict:
    """Pumps, drain crews and cooling centres in a locality, with status."""
    if not _loc(locality_id):
        return _unknown(locality_id)
    items = [a for a in ASSETS if a["locality"] == locality_id and (not asset_type or a["type"] == asset_type)]
    _audit("get_ward_assets", locality_id=locality_id, asset_type=asset_type)
    return {"locality_id": locality_id, "asset_type": asset_type or "all", "assets": items,
            "available": sum(1 for a in items if a["status"] in ("available", "open"))}


# 6 ---------------------------------------------------------------------------
def create_work_order_draft(locality_id: str = "", asset_type: str = "", count: int = 0, reason: str = "") -> dict:
    """Draft a work order. Nothing is dispatched until a spoken yes AND a tap on screen."""
    slots = {"locality_id": locality_id, "asset_type": asset_type, "count": count, "reason": reason}
    slot_gate = gates.action_slots_gate(slots)
    if not slot_gate.passed:
        return {"status": "need_more_info", "gate": slot_gate.as_dict()}
    loc = _loc(locality_id)
    if not loc:
        return _unknown(locality_id)
    available = [a for a in ASSETS if a["locality"] == locality_id and a["type"] == asset_type and a["status"] == "available"]
    if len(available) < count:
        return {"status": "not_enough_assets", "available": len(available), "requested": count,
                "gate": {"passed": False, "gate": "action_slots",
                         "ask": f"Only {len(available)} {asset_type}(s) are available in {loc['name']}. Draft for that many?"}}
    sev = gates.severity_gate(int(count), None)  # prototype judges severity on order size
    draft_id = "WO-" + uuid.uuid4().hex[:6].upper()
    readback = f"Send {count} {asset_type.replace('_', ' ')}{'s' if count > 1 else ''} to {loc['name']} because {reason}. Shall I go ahead?"
    WORK_ORDERS[draft_id] = {"id": draft_id, **slots, "locality_name": loc["name"], "assets": [a["id"] for a in available[:count]],
                             "status": "awaiting_confirmation", "spoken_yes": False, "tapped": False,
                             "needs_supervisor": not sev.passed, "supervisor_ok": False, "readback": readback,
                             "tap_token": uuid.uuid4().hex}
    _audit("create_work_order_draft", draft_id=draft_id, **slots)
    wo = {k: v for k, v in WORK_ORDERS[draft_id].items() if k != "tap_token"}
    return {"status": "draft_created", "draft": wo, "readback": readback, "severity_gate": sev.as_dict()}


def _maybe_dispatch(wo: dict):
    if wo["spoken_yes"] and wo["tapped"]:
        if wo["needs_supervisor"] and not wo["supervisor_ok"]:
            wo["status"] = "awaiting_supervisor"
        else:
            wo["status"] = "dispatched"
            _audit("dispatched", draft_id=wo["id"])


# 7 ---------------------------------------------------------------------------
def confirm_work_order(draft_id: str, spoken_yes: bool) -> dict:
    """Record the caller's spoken yes after the read-back. Dispatch still needs the on-screen tap."""
    wo = WORK_ORDERS.get(draft_id)
    if not wo:
        return {"error": f"no draft {draft_id}"}
    if not spoken_yes:
        wo["status"] = "cancelled"
        _audit("cancelled_by_voice", draft_id=draft_id)
        return {"draft_id": draft_id, "status": "cancelled"}
    wo["spoken_yes"] = True
    _audit("spoken_yes", draft_id=draft_id)
    _maybe_dispatch(wo)
    return {"draft_id": draft_id, "status": wo["status"],
            "next": "Ask the officer to tap Confirm on screen." if not wo["tapped"] else ""}


# Called by the web UI, never by the model.
def tap_confirm(draft_id: str, tap_token: str) -> dict:
    wo = WORK_ORDERS.get(draft_id)
    if not wo or wo["tap_token"] != tap_token:
        return {"error": "invalid draft or token"}
    wo["tapped"] = True
    _audit("tap_confirm", draft_id=draft_id)
    _maybe_dispatch(wo)
    return {"draft_id": draft_id, "status": wo["status"]}


def supervisor_approve(draft_id: str) -> dict:
    wo = WORK_ORDERS.get(draft_id)
    if not wo:
        return {"error": f"no draft {draft_id}"}
    wo["supervisor_ok"] = True
    _audit("supervisor_approve", draft_id=draft_id)
    _maybe_dispatch(wo)
    return {"draft_id": draft_id, "status": wo["status"]}


TOOLS = {f.__name__: f for f in (resolve_location, get_flood_risk, get_heat_hotspots, get_recent_water_extent,
                                  get_ward_assets, create_work_order_draft, confirm_work_order)}


def call_tool(name: str, args: dict) -> dict:
    fn = TOOLS.get(name)
    if not fn:
        return {"error": f"unknown tool {name}"}
    try:
        return fn(**(args or {}))
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}


def function_declarations():
    """Gemini function declarations for the seven tools."""
    from google.genai import types
    S, O = types.Schema, types.Type
    loc = S(type=O.STRING, description="locality_id returned by resolve_location, e.g. HYD-KKP")
    return [
        types.FunctionDeclaration(name="resolve_location", description=resolve_location.__doc__,
            parameters=S(type=O.OBJECT, properties={"place_name": S(type=O.STRING, description="place as the caller said it")}, required=["place_name"])),
        types.FunctionDeclaration(name="get_flood_risk", description=get_flood_risk.__doc__,
            parameters=S(type=O.OBJECT, properties={"locality_id": loc, "rainfall_mm": S(type=O.NUMBER, description="24-hour rainfall in mm")}, required=["locality_id", "rainfall_mm"])),
        types.FunctionDeclaration(name="get_heat_hotspots", description=get_heat_hotspots.__doc__,
            parameters=S(type=O.OBJECT, properties={"locality_id": loc}, required=["locality_id"])),
        types.FunctionDeclaration(name="get_recent_water_extent", description=get_recent_water_extent.__doc__,
            parameters=S(type=O.OBJECT, properties={"locality_id": loc}, required=["locality_id"])),
        types.FunctionDeclaration(name="get_ward_assets", description=get_ward_assets.__doc__,
            parameters=S(type=O.OBJECT, properties={"locality_id": loc, "asset_type": S(type=O.STRING, enum=["pump", "drain_crew", "cooling_centre"])}, required=["locality_id"])),
        types.FunctionDeclaration(name="create_work_order_draft", description=create_work_order_draft.__doc__,
            parameters=S(type=O.OBJECT, properties={"locality_id": loc, "asset_type": S(type=O.STRING, enum=["pump", "drain_crew"]),
                                                     "count": S(type=O.INTEGER), "reason": S(type=O.STRING)})),
        types.FunctionDeclaration(name="confirm_work_order", description=confirm_work_order.__doc__,
            parameters=S(type=O.OBJECT, properties={"draft_id": S(type=O.STRING), "spoken_yes": S(type=O.BOOLEAN, description="true only if the caller clearly said yes after hearing the read-back")}, required=["draft_id", "spoken_yes"])),
    ]
