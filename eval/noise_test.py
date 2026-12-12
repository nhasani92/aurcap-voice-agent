"""Noise robustness test: play each recorded question to Gemini at several noise levels.

    python -m eval.noise_test --clips eval/clips --noise eval/street_noise.wav --out eval/results.csv

clips/expected.csv has columns: file,expected_locality_id
(e.g. kkp_telugu_01.wav,HYD-KKP). Clips and noise must be 16-bit mono WAV at the same sample rate.
For each clip and each level (clean, 20, 10, 5 dB SNR) it records whether the agent resolved the right
locality, refused to guess (location gate), or got it wrong. Wrong is the number that must stay at zero.
"""
import argparse
import csv
import io
import wave
from pathlib import Path

import numpy as np

LEVELS = [None, 20, 10, 5]  # None = clean


def read_wav(path):
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, f"{path}: need 16-bit mono"
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64), w.getframerate()


def to_wav_bytes(samples, rate):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(np.clip(samples, -32768, 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def mix_at_snr(speech, noise, snr_db):
    if snr_db is None:
        return speech
    noise = np.resize(noise, speech.shape)
    p_s, p_n = np.mean(speech ** 2), np.mean(noise ** 2)
    scale = np.sqrt(p_s / (p_n * 10 ** (snr_db / 10)))
    return speech + noise * scale


def outcome(trace, expected):
    for step in trace:
        if step["tool"] == "resolve_location":
            r = step["result"]
            if not r["gate"]["passed"]:
                return "refused"
            return "correct" if r.get("locality_id") == expected else "wrong"
    return "no_location_call"


def main():
    from aurcap_voice.agent import Conversation

    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--noise", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("eval/results.csv"))
    a = ap.parse_args()
    noise, n_rate = read_wav(a.noise)
    rows = []
    with open(a.clips / "expected.csv") as f:
        cases = list(csv.DictReader(f))
    for case in cases:
        speech, rate = read_wav(a.clips / case["file"])
        assert rate == n_rate, "clip and noise sample rates differ"
        for snr in LEVELS:
            audio = to_wav_bytes(mix_at_snr(speech, noise, snr), rate)
            res = Conversation().turn(audio=audio, mime_type="audio/wav")
            rows.append({"file": case["file"], "snr_db": "clean" if snr is None else snr,
                         "expected": case["expected_locality_id"], "outcome": outcome(res["trace"], case["expected_locality_id"]),
                         "answer": res["answer"]})
            print(rows[-1]["file"], rows[-1]["snr_db"], rows[-1]["outcome"])
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\nlevel   runs  correct  refused  wrong")
    for snr in LEVELS:
        key = "clean" if snr is None else snr
        sub = [r for r in rows if r["snr_db"] == key]
        c = lambda o: sum(r["outcome"] == o for r in sub)
        print(f"{str(key):6} {len(sub):5} {c('correct'):8} {c('refused'):8} {c('wrong'):6}")


if __name__ == "__main__":
    main()
