import numpy as np

from eval.noise_test import mix_at_snr, outcome


def test_mix_hits_target_snr():
    rng = np.random.default_rng(0)
    speech = np.sin(np.linspace(0, 400 * np.pi, 16000)) * 8000
    noise = rng.normal(0, 3000, 16000)
    for snr in (20, 10, 5):
        mixed = mix_at_snr(speech, noise, snr)
        added = mixed - speech
        measured = 10 * np.log10(np.mean(speech ** 2) / np.mean(added ** 2))
        assert abs(measured - snr) < 0.01


def test_outcome_labels():
    ok = [{"tool": "resolve_location", "result": {"gate": {"passed": True}, "locality_id": "HYD-KKP"}}]
    no = [{"tool": "resolve_location", "result": {"gate": {"passed": False}}}]
    assert outcome(ok, "HYD-KKP") == "correct"
    assert outcome(ok, "HYD-UPL") == "wrong"
    assert outcome(no, "HYD-KKP") == "refused"
