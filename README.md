# AURCAP Voice

A Gemini voice agent that lets a Hyderabad municipal field officer ask, in English, Telugu or Hindi,
"will Kukatpally waterlog if we get 80 mm tonight?" and get a short spoken answer from GIS data, then
draft a pump or drain-crew work order that is only dispatched after a spoken yes **and** a tap on screen.

Team AURCAP · Build with Google Gemini (PS1).

## What is in this prototype

| Part | File |
|---|---|
| Seven typed GIS tools the model may call | `aurcap_voice/tools.py` |
| Four confidence gates (location ≥ 0.85, answer ≥ 0.75, action slots, severity) | `aurcap_voice/gates.py` |
| Gemini turn loop with function calling, audio or text in | `aurcap_voice/agent.py` |
| Real-time voice from a laptop mic with the Gemini Live API | `aurcap_voice/live.py` |
| Press-to-talk web page with map and work-order panel | `server.py`, `static/index.html` |
| Noise robustness test (clean, 20, 10, 5 dB SNR) | `eval/noise_test.py` |
| Tests (no API key needed) | `tests/` |

Tools: `resolve_location`, `get_flood_risk`, `get_heat_hotspots`, `get_recent_water_extent`,
`get_ward_assets`, `create_work_order_draft`, `confirm_work_order`.

**Data:** `aurcap_voice/data/hyderabad_demo.json` covers 12 Hyderabad localities with English, Telugu and
Hindi names. Locality centres are approximate; every risk, heat, water and asset value is a demo
placeholder, not a measurement. The full design replaces it with an Earth Engine → BigQuery precompute
(JRC surface water, SRTM, CHIRPS/IMD rainfall, Landsat LST).

## How the safety flow works

1. The model must call `resolve_location` first. Below 0.85 confidence it asks "Did you mean …?" instead of guessing.
2. Data answers below 0.75 confidence are withheld and offered to a GIS analyst.
3. A work order needs area, asset type, count and reason; the agent asks for whatever is missing.
4. The agent reads the order back. A spoken yes is recorded with `confirm_work_order`, but dispatch also
   needs the officer's tap on screen, which uses a token the model never sees. Orders of 3+ units also need a supervisor.

Every tool call is written to an audit log (`/api/audit`).

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env   # add GEMINI_API_KEY from Google AI Studio, or Vertex AI settings
export $(grep -v '^#' .env | xargs)
uvicorn server:app --port 8080
# open http://localhost:8080, hold the button and ask a question
```

Real-time voice from the terminal (Gemini Live API):

```bash
pip install sounddevice
python -m aurcap_voice.live
```

Models are set by `AURCAP_MODEL` (default `gemini-3.5-flash`) and `AURCAP_LIVE_MODEL`
(default `gemini-3.1-flash-live-preview`).

## Tests

```bash
pip install pytest httpx
python -m pytest -q
```

The tests run without an API key: they check the tools, all four gates, the two-step confirmation,
the Gemini tool-calling loop against a scripted model, the web API, and the noise-mixing maths.

## Noise test

Record each question as 16-bit mono WAV in `eval/clips/`, list them in `eval/clips/expected.csv`
(`file,expected_locality_id`), add a street-noise WAV, then:

```bash
python -m eval.noise_test --clips eval/clips --noise eval/street_noise.wav
```

It prints correct / refused / wrong per noise level. "Wrong" is the number that must stay at zero.

## Deploy to Cloud Run

```bash
gcloud run deploy aurcap-voice --source . --region asia-south1 \
  --set-env-vars GOOGLE_GENAI_USE_VERTEXAI=true,GOOGLE_CLOUD_PROJECT=<project>,GOOGLE_CLOUD_LOCATION=us-central1 \
  --allow-unauthenticated
```

The browser needs HTTPS for the microphone, which Cloud Run provides.

## Not built yet

Earth Engine/BigQuery data, Firestore storage for orders and audit, sign-in for officers and supervisors.
