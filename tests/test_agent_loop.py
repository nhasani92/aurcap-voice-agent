"""Runs the Gemini turn loop against a scripted stand-in for the model (no API key needed)."""
from types import SimpleNamespace

from google.genai import types

from aurcap_voice import tools
from aurcap_voice.agent import Conversation


def call(name, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def say(text):
    return types.Part.from_text(text=text)


class ScriptedModel:
    """Returns pre-written model turns in order, and records what it was sent."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.seen.append(list(contents))
        parts = self.turns.pop(0)
        return SimpleNamespace(candidates=[SimpleNamespace(content=types.Content(role="model", parts=parts))])


def test_demo_script_flood_question_then_order():
    model = ScriptedModel([
        [call("resolve_location", place_name="Kukatpally")],
        [call("get_flood_risk", locality_id="HYD-KKP", rainfall_mm=80)],
        [say("Kukatpally is at medium waterlogging risk with 80 mm tonight.")],
        [call("create_work_order_draft", locality_id="HYD-KKP", asset_type="pump", count=2, reason="80 mm rain forecast")],
        [say("Send 2 pumps to Kukatpally because 80 mm rain forecast. Shall I go ahead?")],
        [call("confirm_work_order", draft_id="__DRAFT__", spoken_yes=True)],
        [say("Noted. Please tap Confirm on screen to dispatch.")],
    ])
    conv = Conversation(client=model)
    r1 = conv.turn(text="Ee raatri 80 mm varsham padithe Kukatpally lo neeru nilustunda?")
    assert [t["tool"] for t in r1["trace"]] == ["resolve_location", "get_flood_risk"]
    assert r1["trace"][1]["result"]["risk_level"] == "medium"

    r2 = conv.turn(text="Kukatpally mein do pump bhej do.")
    did = r2["trace"][0]["result"]["draft"]["id"]
    # patch the scripted confirm call with the real draft id
    model.turns[0][0].function_call.args["draft_id"] = did
    r3 = conv.turn(text="Haan, bhej do.")
    assert r3["trace"][0]["result"]["status"] == "awaiting_confirmation"
    assert "dispatched" not in r3["answer"].lower()
    assert tools.tap_confirm(did, tools.WORK_ORDERS[did]["tap_token"])["status"] == "dispatched"


def test_tool_results_go_back_to_model():
    model = ScriptedModel([[call("resolve_location", place_name="Uppal")], [say("ok")]])
    Conversation(client=model).turn(text="Uppal heat?")
    last = model.seen[-1][-1]
    assert last.parts[0].function_response.name == "resolve_location"
    assert last.parts[0].function_response.response["result"]["locality_id"] == "HYD-UPL"


def test_audio_part_is_sent():
    model = ScriptedModel([[say("ok")]])
    Conversation(client=model).turn(audio=b"\x00\x01", mime_type="audio/webm")
    first = model.seen[0][0]
    assert first.parts[0].inline_data.mime_type == "audio/webm"


def test_runaway_tool_loop_stops():
    model = ScriptedModel([[call("resolve_location", place_name="Uppal")]] * 10)
    r = Conversation(client=model).turn(text="loop")
    assert r["answer"].startswith("Sorry") and len(r["trace"]) == 6
