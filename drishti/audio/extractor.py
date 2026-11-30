"""
DRISHTI Audio — Acoustic Cadence & Energy Feature Extraction.
Milestone 2.4 Implementation.

Extracts discrete physical acoustic features from raw audio chunks using Librosa.

STRICT PRIVACY GUARANTEES:
- Computes acoustic energy distribution and dialogue cadence in RAM.
- Audio chunks are processed and immediately discarded.
- ZERO lexical recording, conversation eavesdropping, or speech-to-text storage.
- ZERO affective, emotional, or psychological inference.
"""

from __future__ import annotations

import math
from typing import Optional, Union
import librosa
import numpy as np

from drishti.core.types import AcousticFrame, DataSource


class AcousticFeatureExtractor:
    """
    Acoustic feature extractor for classroom cadence analysis.
    
    Transforms raw PCM audio waveform buffers into validated AcousticFrame instances.
    """

    def __init__(
        self,
        default_sample_rate: int = 16000,
        silence_threshold_db: float = -45.0,
    ) -> None:
        self.default_sample_rate = default_sample_rate
        self.silence_threshold_db = silence_threshold_db

    def extract_acoustic_frame(
        self,
        audio_chunk: np.ndarray,
        sample_rate: Optional[int] = None,
        timestamp_seconds: float = 0.0,
        frame_index: int = 0,
    ) -> AcousticFrame:
        """
        Extracts acoustic cadence features from a raw PCM audio chunk.

        Parameters:
            audio_chunk (np.ndarray): 1D or 2D audio samples (float32 [-1, 1] or int16).
            sample_rate (int, optional): Audio sample rate in Hz. Defaults to 16000 Hz.
            timestamp_seconds (float): Timestamp offset in seconds from session start.
            frame_index (int): Monotonic frame index.

        Returns:
            AcousticFrame: Strongly-typed, validated acoustic metrics.

        Raises:
            TypeError: If audio_chunk is not a numpy array or types are invalid.
            ValueError: If audio_chunk is empty, or sample_rate/timestamp are invalid.
        """
        if not isinstance(audio_chunk, np.ndarray):
            raise TypeError(f"audio_chunk must be np.ndarray, got {type(audio_chunk).__name__}")
        if audio_chunk.size == 0:
            raise ValueError("audio_chunk cannot be empty")

        sr = sample_rate if sample_rate is not None else self.default_sample_rate
        if not isinstance(sr, int) or sr <= 0 or sr > 192000:
            raise ValueError(f"sample_rate must be positive integer <= 192000, got {sr}")

        if not isinstance(timestamp_seconds, (int, float)):
            raise TypeError("timestamp_seconds must be a number")
        ts = float(timestamp_seconds)
        if math.isnan(ts) or math.isinf(ts) or ts < 0.0:
            raise ValueError(f"timestamp_seconds must be non-negative finite float, got {ts}")

        if not isinstance(frame_index, int) or frame_index < 0:
            raise ValueError(f"frame_index must be non-negative integer, got {frame_index}")

        # Convert to 1D float32 normalized in [-1.0, 1.0]
        y = audio_chunk.astype(np.float32)
        if y.ndim == 2:
            # Average across channels if stereo
            y = np.mean(y, axis=1 if y.shape[1] == 2 else 0)
        elif y.ndim > 2:
            raise ValueError(f"audio_chunk has unsupported ndim={y.ndim}")

        # Check for integer PCM (e.g. int16 range)
        max_abs = float(np.max(np.abs(y))) if y.size > 0 else 0.0
        if max_abs > 1.5:
            # Normalize int16 range to [-1.0, 1.0]
            y = y / 32768.0

        # Replace non-finite values if present
        y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
        y = np.clip(y, -1.0, 1.0)

        # 1. Root Mean Square (RMS) Energy in decibels
        rms_val = float(np.sqrt(np.mean(np.square(y)))) if y.size > 0 else 0.0
        if rms_val > 1e-5:
            rms_db = float(np.clip(20.0 * math.log10(rms_val), -90.0, 0.0))
        else:
            rms_db = -90.0

        # 2. Silence Fraction (sub-frame analysis)
        hop_length = max(128, int(sr * 0.02))  # 20 ms sub-windows
        frame_length = hop_length * 2
        if len(y) >= frame_length:
            sub_rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
            sub_db = librosa.amplitude_to_db(sub_rms, ref=1.0)
            silent_count = int(np.sum(sub_db < self.silence_threshold_db))
            silence_fraction = float(np.clip(silent_count / max(len(sub_db), 1), 0.0, 1.0))
        else:
            silence_fraction = 1.0 if rms_db < self.silence_threshold_db else 0.0

        # 3. Dominant Frequency / Spectral Centroid
        if len(y) >= 256:
            centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)[0]
            dom_freq = float(np.clip(np.mean(centroid), 0.0, 8000.0))
        else:
            dom_freq = 0.0

        # 4. Spectral Flux (Onset Envelope Rate)
        if len(y) >= 256:
            onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
            flux = float(np.clip(np.mean(onset_env) / 5.0, 0.0, 1.0))
        else:
            flux = 0.0

        # 5. Speech Cadence Bursts (onsets per second)
        chunk_dur_sec = len(y) / float(sr)
        if len(y) >= 256 and chunk_dur_sec > 0.05:
            onsets = librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop_length, units='time')
            burst_rate = float(np.clip(len(onsets) / chunk_dur_sec, 0.0, 10.0))
        else:
            burst_rate = 0.0

        # 6. Turn-taking active flag
        turn_taking_active = bool(
            burst_rate >= 3.0 and
            rms_db >= -28.0 and
            silence_fraction < 0.35
        )

        return AcousticFrame(
            timestamp_seconds=ts,
            frame_index=frame_index,
            rms_energy_db=rms_db,
            spectral_flux=flux,
            dominant_frequency_hz=dom_freq,
            silence_fraction=silence_fraction,
            speech_cadence_bursts=burst_rate,
            turn_taking_active=turn_taking_active,
            data_source=DataSource.HARDWARE_SENSOR,
        )
