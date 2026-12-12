from fastapi.testclient import TestClient

import server
from aurcap_voice import tools


class FakeConv:
    def turn(self, text=None, audio=None, mime_type=None):
        r1 = tools.resolve_location("Kukatpally")
        r2 = tools.create_work_order_draft("HYD-KKP", "pump", 1, "waterlogging")
        return {"answer": r2["readback"], "trace": [
            {"tool": "resolve_location", "args": {}, "result": r1},
            {"tool": "create_work_order_draft", "args": {}, "result": r2}]}


def test_page_and_health():
    c = TestClient(server.app)
    assert "AURCAP Voice" in c.get("/").text
    assert c.get("/api/health").json()["ok"]
    assert len(c.get("/api/localities").json()) == 12


def test_turn_without_key_is_clear(monkeypatch):
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI"):
        monkeypatch.delenv(k, raising=False)
    r = TestClient(server.app).post("/api/turn", data={"text": "hi"})
    assert r.status_code == 503


def test_turn_returns_map_point_and_tap_flow(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(server, "Conversation", FakeConv)
    c = TestClient(server.app)
    j = c.post("/api/turn", data={"text": "send a pump to Kukatpally"}).json()
    assert j["place"]["name"] == "Kukatpally"
    wo = j["drafts"][0]
    tools.confirm_work_order(wo["id"], True)
    assert c.post(f"/api/workorders/{wo['id']}/tap", data={"tap_token": wo["tap_token"]}).json()["status"] == "dispatched"
