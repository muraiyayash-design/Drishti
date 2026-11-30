"""
DRISHTI Video — Video File & Audio Extraction Ingestion Pipeline.
Extracts synchronized visual frames and audio chunks from video files (.mp4, .mov, .avi)
for downstream processing in ObservationPipeline.

ETHICAL CHARTER & CONSTRAINTS:
- Ephemeral in-memory streaming: frames and audio chunks are read iteratively and discarded.
- ZERO disk caching of extracted frames or raw audio chunks.
- Graceful audio fallback: if video is silent or lacks an audio track, synthesizes ambient room tone.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Generator, Optional, Tuple, Union
import cv2
import numpy as np


class VideoStreamReader:
    """
    Ingests video files (.mp4, .avi, .mov) and yields synchronized (image_frame, audio_chunk, timestamp).
    """

    def __init__(
        self,
        video_path: Union[str, Path],
        target_sample_rate: int = 16000,
    ) -> None:
        self.video_path = Path(video_path)
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        self.target_sample_rate = target_sample_rate

        # Probe video metadata using cv2.VideoCapture
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise ValueError(f"OpenCV could not open video: {self.video_path}")

        self.native_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration_seconds = self.total_frames / self.native_fps if self.native_fps > 0 else 0.0
        cap.release()

        # Extract complete audio track into RAM (or synthesize room tone if missing)
        self._audio_buffer = self._extract_audio_buffer()

    def _extract_audio_buffer(self) -> np.ndarray:
        """
        Extracts mono float32 audio at target_sample_rate from the video using ffmpeg pipe.
        Falls back to gentle ambient silence/room tone if ffmpeg is missing or video has no audio.
        """
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            try:
                cmd = [
                    ffmpeg_bin, "-i", str(self.video_path),
                    "-vn", "-f", "f32le", "-ac", "1",
                    "-ar", str(self.target_sample_rate), "-"
                ]
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                if proc.returncode == 0 and len(proc.stdout) > 0:
                    raw_audio = np.frombuffer(proc.stdout, dtype=np.float32)
                    if raw_audio.size > 0:
                        return raw_audio
            except Exception:
                pass

        # Fallback: synthesize ambient room tone (-50 dB white noise) for the video duration
        total_samples = max(int(self.duration_seconds * self.target_sample_rate), self.target_sample_rate)
        # Low-amplitude ambient noise floor (approx -50 dB)
        rng = np.random.RandomState(42)
        ambient_tone = (rng.normal(0.0, 0.003, total_samples)).astype(np.float32)
        return ambient_tone

    def iterate_frames(
        self,
        analysis_fps: float = 2.0,
        max_duration: Optional[float] = None,
    ) -> Generator[Tuple[np.ndarray, np.ndarray, float, int], None, None]:
        """
        Streams synchronized video frames and corresponding audio chunks at analysis_fps cadence.

        Parameters:
            analysis_fps (float): Desired analysis frequency in frames per second (e.g. 1.0, 2.0, 5.0).
            max_duration (float, optional): Maximum video duration in seconds to process.

        Yields:
            Tuple[np.ndarray, np.ndarray, float, int]:
                - frame (np.ndarray): BGR uint8 image frame
                - audio_chunk (np.ndarray): 1D float32 audio waveform for this time interval
                - timestamp_seconds (float): Timestamp offset from start
                - frame_index (int): Monotonic frame index
        """
        if analysis_fps <= 0.0 or analysis_fps > self.native_fps:
            analysis_fps = min(self.native_fps, 5.0)

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to reopen video stream: {self.video_path}")

        frame_step = max(1, int(round(self.native_fps / analysis_fps)))
        step_duration = frame_step / self.native_fps
        samples_per_step = int(step_duration * self.target_sample_rate)

        current_frame_pos = 0
        output_index = 0
        effective_max_duration = max_duration if max_duration is not None else self.duration_seconds

        try:
            while cap.isOpened():
                ts = current_frame_pos / self.native_fps
                if ts > effective_max_duration:
                    break

                cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_pos)
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                # Extract audio chunk corresponding to this time window [ts, ts + step_duration]
                start_sample = int(ts * self.target_sample_rate)
                end_sample = start_sample + samples_per_step
                if start_sample < len(self._audio_buffer):
                    audio_chunk = self._audio_buffer[start_sample:end_sample]
                    if len(audio_chunk) < samples_per_step:
                        # Pad with trailing zero/ambient if at the very end
                        pad_len = samples_per_step - len(audio_chunk)
                        audio_chunk = np.pad(audio_chunk, (0, pad_len), mode="constant")
                else:
                    audio_chunk = np.zeros(samples_per_step, dtype=np.float32)

                yield frame, audio_chunk, ts, output_index

                current_frame_pos += frame_step
                output_index += 1
        finally:
            cap.release()
