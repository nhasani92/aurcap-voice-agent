"""Web prototype: press-to-talk in the browser, Gemini answers with tool calls, map + work-order panel.

    uvicorn server:app --port 8080
"""
import os
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from aurcap_voice import tools
from aurcap_voice.agent import TEXT_MODEL, Conversation

app = FastAPI(title="AURCAP Voice")
# Lets the AURCAP GIS dashboard on GitHub Pages call /api/turn. Add more origins with AURCAP_ALLOWED_ORIGINS.
_ORIGINS = ["https://nhasani92.github.io"] + [o.strip() for o in os.getenv("AURCAP_ALLOWED_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])
STATIC = Path(__file__).parent / "static"
SESSIONS: dict[str, Conversation] = {}


def _has_credentials() -> bool:
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_GENAI_USE_VERTEXAI"))


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "model": TEXT_MODEL, "credentials": _has_credentials()}


@app.get("/api/localities")
def localities():
    return [{"id": l["id"], "name": l["name"], "lat": l["lat"], "lon": l["lon"]} for l in tools.LOCALITIES.values()]


@app.post("/api/turn")
async def turn(session_id: str = Form(""), text: str = Form(""), audio: UploadFile | None = File(None)):
    if not _has_credentials():
        raise HTTPException(503, "Set GEMINI_API_KEY (or Vertex AI settings) to talk to Gemini.")
    sid = session_id or uuid.uuid4().hex
    conv = SESSIONS.setdefault(sid, Conversation())
    audio_bytes = await audio.read() if audio else None
    mime = (audio.content_type or "audio/webm").split(";")[0] if audio else "audio/webm"
    result = conv.turn(text=text or None, audio=audio_bytes, mime_type=mime)
    place, drafts = None, []
    for step in result["trace"]:
        r = step["result"]
        if step["tool"] == "resolve_location" and r.get("locality_id"):
            place = {"name": r["name"], "lat": r["lat"], "lon": r["lon"]}
        if step["tool"] in ("create_work_order_draft", "confirm_work_order"):
            did = (r.get("draft") or {}).get("id") or r.get("draft_id")
            if did and did in tools.WORK_ORDERS:
                wo = tools.WORK_ORDERS[did]
                drafts.append({k: wo[k] for k in ("id", "readback", "status", "needs_supervisor", "tap_token")})
    return {"session_id": sid, "answer": result["answer"], "trace": result["trace"], "place": place, "drafts": drafts}


@app.post("/api/workorders/{draft_id}/tap")
def tap(draft_id: str, tap_token: str = Form(...)):
    return tools.tap_confirm(draft_id, tap_token)


@app.post("/api/workorders/{draft_id}/supervisor")
def supervisor(draft_id: str):
    return tools.supervisor_approve(draft_id)


@app.get("/api/audit")
def audit():
    return tools.AUDIT_LOG[-50:]


app.mount("/static", StaticFiles(directory=STATIC), name="static")
