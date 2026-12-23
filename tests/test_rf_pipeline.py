"""Tests for Part 2 RF vocal-tract S21 simulator, feature extractor, and CTC decoding."""

from __future__ import annotations

import numpy as np

from part2_rf_vocal_tract.capture.vna_stream import SyntheticVocalTractRFStreamer
from part2_rf_vocal_tract.training.rf_ctc_model import (
    ARPABET_PHONEMES,
    PHONEME_TO_ID,
    extract_rf_features,
    greedy_ctc_decode,
)


def test_synthetic_rf_stream_and_feature_extraction():
    streamer = SyntheticVocalTractRFStreamer(n_freqs=64, n_rx=2, sweep_hz=100.0)
    sweeps = streamer.simulate_sequence(["SIL", "AA", "K", "IY", "UW", "SIL"], frames_per_phoneme=10)

    assert len(sweeps) == 60
    assert sweeps[0].s21_complex.shape == (2, 64)
    assert np.isclose(sweeps[0].freqs_hz[0], 1.0e9)
    assert np.isclose(sweeps[0].freqs_hz[-1], 2.5e9)

    feats = extract_rf_features(sweeps, normalize_session=True)
    # 4 planes (mag, phase, d_mag, d_phase) * 2 RX channels = 8 feature channels
    assert feats.shape == (60, 8, 64)
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()

    # Different vocal tract shapes (/AA/ vs /IY/) should produce distinct mean S21 magnitudes
    aa_mag = np.mean([np.abs(s.s21_complex) for s in sweeps if s.label == "AA"], axis=0)
    iy_mag = np.mean([np.abs(s.s21_complex) for s in sweeps if s.label == "IY"], axis=0)
    assert float(np.linalg.norm(aa_mag - iy_mag)) > 0.15


def test_greedy_ctc_decode_collapses_repeats_and_blanks():
    vocab = len(ARPABET_PHONEMES)
    logits = np.full((8, vocab), -10.0, dtype=np.float32)
    seq = [0, PHONEME_TO_ID["K"], PHONEME_TO_ID["K"], 0, PHONEME_TO_ID["AE"], PHONEME_TO_ID["T"], PHONEME_TO_ID["T"], 0]
    for t, idx in enumerate(seq):
        logits[t, idx] = 10.0

    assert greedy_ctc_decode(logits) == ["K", "AE", "T"]
