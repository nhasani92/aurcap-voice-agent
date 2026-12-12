"""One conversational turn with Gemini: audio or text in, tool calls, spoken-style answer out."""
import os

from google import genai
from google.genai import types

from . import tools

TEXT_MODEL = os.getenv("AURCAP_MODEL", "gemini-3.5-flash")
LIVE_MODEL = os.getenv("AURCAP_LIVE_MODEL", "gemini-3.1-flash-live-preview")
MAX_TOOL_ROUNDS = 6

SYSTEM_PROMPT = """You are AURCAP Voice, a voice assistant for Hyderabad municipal field officers.
Scope: Hyderabad localities only. Topics: flood and waterlogging risk, heat hotspots, recent standing water,
pumps, drain crews and cooling centres, and drafting work orders.

Rules:
1. Always call resolve_location before any other tool. If its gate did not pass, ask the caller the gate's
   "ask" question and stop. Never guess a place.
2. If a data tool's gate did not pass, say its "ask" text instead of giving numbers.
3. Answer in the language the caller used (English, Telugu or Hindi). Keep answers to two short spoken sentences.
   Give the number and what it means for the officer.
4. Work orders: call create_work_order_draft. If it returns need_more_info, ask for what is missing.
   If it returns a draft, read the "readback" sentence aloud and wait. Only when the caller clearly says yes,
   call confirm_work_order with spoken_yes=true; if they say no, call it with spoken_yes=false.
   Never say an order is dispatched unless confirm_work_order returned status "dispatched".
   After a spoken yes, remind them to tap Confirm on screen. High-severity orders need a supervisor.
5. Never invent data. All numbers come from tools.
"""


def make_client():
    # Uses GEMINI_API_KEY / GOOGLE_API_KEY, or Vertex AI when GOOGLE_GENAI_USE_VERTEXAI=true.
    return genai.Client()


def tool_config():
    return [types.Tool(function_declarations=tools.function_declarations())]


class Conversation:
    """Keeps the turn history for one caller session."""

    def __init__(self, client=None, model=TEXT_MODEL):
        self.client = client or make_client()
        self.model = model
        self.history: list[types.Content] = []
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=tool_config(),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )

    def turn(self, text: str | None = None, audio: bytes | None = None, mime_type: str = "audio/webm") -> dict:
        parts = []
        if audio:
            parts.append(types.Part.from_bytes(data=audio, mime_type=mime_type))
            parts.append(types.Part.from_text(text="(The caller's request is in the audio above.)"))
        if text:
            parts.append(types.Part.from_text(text=text))
        self.history.append(types.Content(role="user", parts=parts))
        trace = []
        for _ in range(MAX_TOOL_ROUNDS):
            resp = self.client.models.generate_content(model=self.model, contents=self.history, config=self.config)
            content = resp.candidates[0].content
            self.history.append(content)
            calls = [p.function_call for p in (content.parts or []) if p.function_call]
            if not calls:
                answer = "".join(p.text or "" for p in (content.parts or []) if p.text).strip()
                return {"answer": answer, "trace": trace}
            responses = []
            for fc in calls:
                result = tools.call_tool(fc.name, dict(fc.args or {}))
                trace.append({"tool": fc.name, "args": dict(fc.args or {}), "result": result})
                responses.append(types.Part.from_function_response(name=fc.name, response={"result": result}))
            self.history.append(types.Content(role="user", parts=responses))
        return {"answer": "Sorry, I couldn't finish that request. Please ask again.", "trace": trace}
