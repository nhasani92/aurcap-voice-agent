"""Real-time voice with the Gemini Live API from a laptop microphone.

    python -m aurcap_voice.live

Needs: pip install sounddevice, a microphone, and GEMINI_API_KEY (or Vertex AI settings).
"""
import asyncio

import numpy as np
import sounddevice as sd
from google.genai import types

from . import tools
from .agent import LIVE_MODEL, SYSTEM_PROMPT, make_client, tool_config

IN_RATE, OUT_RATE, CHUNK = 16000, 24000, 1600  # 100 ms of 16 kHz mono PCM


async def main():
    client = make_client()
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=SYSTEM_PROMPT,
        tools=tool_config(),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )
    loop = asyncio.get_running_loop()
    mic_q: asyncio.Queue = asyncio.Queue()
    speaker = sd.OutputStream(samplerate=OUT_RATE, channels=1, dtype="int16")
    speaker.start()

    def on_mic(indata, frames, t, status):
        loop.call_soon_threadsafe(mic_q.put_nowait, bytes(indata))

    async with client.aio.live.connect(model=LIVE_MODEL, config=config) as session:
        print(f"AURCAP Voice is listening ({LIVE_MODEL}). Speak; Ctrl+C to stop.")

        async def send_audio():
            with sd.RawInputStream(samplerate=IN_RATE, channels=1, dtype="int16", blocksize=CHUNK, callback=on_mic):
                while True:
                    chunk = await mic_q.get()
                    await session.send_realtime_input(audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={IN_RATE}"))

        async def receive():
            while True:
                async for msg in session.receive():
                    sc = msg.server_content
                    if sc and sc.model_turn:
                        for part in sc.model_turn.parts or []:
                            if part.inline_data and part.inline_data.data:
                                speaker.write(np.frombuffer(part.inline_data.data, dtype=np.int16))
                    if sc and sc.input_transcription and sc.input_transcription.text:
                        print("caller:", sc.input_transcription.text)
                    if sc and sc.output_transcription and sc.output_transcription.text:
                        print("agent:", sc.output_transcription.text)
                    if msg.tool_call:
                        replies = []
                        for fc in msg.tool_call.function_calls:
                            result = tools.call_tool(fc.name, dict(fc.args or {}))
                            print(f"tool {fc.name}({dict(fc.args or {})}) -> {result.get('status', result.get('risk_level', 'ok'))}")
                            replies.append(types.FunctionResponse(id=fc.id, name=fc.name, response={"result": result}))
                        await session.send_tool_response(function_responses=replies)

        await asyncio.gather(send_audio(), receive())


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
