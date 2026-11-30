"""
DRISHTI — Video Stream Ingestion Unit Tests.
ZERO SYNTAX — Multimodal Classroom Intelligence.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from drishti.video.ingest import VideoStreamReader


SAMPLE_VIDEO_PATH = Path("sample_data/classroom_multimodal.mp4")


class TestVideoStreamReader:
    """Verifies video probing, frame streaming, and audio chunk synchronization."""

    def test_missing_video_raises_filenotfound(self):
        with pytest.raises(FileNotFoundError, match="Video file not found"):
            VideoStreamReader("non_existent_video.mp4")

    @pytest.mark.skipif(not SAMPLE_VIDEO_PATH.is_file(), reason="Sample video not downloaded")
    def test_video_metadata_probing(self):
        reader = VideoStreamReader(SAMPLE_VIDEO_PATH)
        assert reader.width == 1920
        assert reader.height == 1080
        assert reader.native_fps == 30.0
        assert reader.total_frames == 984
        assert 32.0 <= reader.duration_seconds <= 33.0
        assert len(reader._audio_buffer) > 0

    @pytest.mark.skipif(not SAMPLE_VIDEO_PATH.is_file(), reason="Sample video not downloaded")
    def test_iterate_frames_synchronization(self):
        reader = VideoStreamReader(SAMPLE_VIDEO_PATH, target_sample_rate=16000)
        # Test 2 seconds at 2 FPS = 4 frames
        steps = list(reader.iterate_frames(analysis_fps=2.0, max_duration=2.0))
        assert len(steps) >= 4

        for frame, audio_chunk, ts, idx in steps:
            assert isinstance(frame, np.ndarray)
            assert frame.dtype == np.uint8
            assert frame.shape == (1080, 1920, 3)

            assert isinstance(audio_chunk, np.ndarray)
            assert audio_chunk.dtype == np.float32
            # At 2 FPS with 16 kHz, each step is ~0.5s = ~8000 samples
            assert len(audio_chunk) == 8000
            assert ts >= 0.0
            assert idx >= 0

    def test_synthetic_ambient_audio_fallback(self, tmp_path):
        """Creates a dummy video without audio to verify the ambient room tone generator."""
        import cv2
        dummy_video = tmp_path / "silent_test.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(dummy_video), fourcc, 10.0, (64, 64))
        for _ in range(10):  # 1 second of video
            frame = np.full((64, 64, 3), 128, dtype=np.uint8)
            out.write(frame)
        out.release()

        reader = VideoStreamReader(dummy_video, target_sample_rate=16000)
        assert reader.duration_seconds == 1.0
        assert len(reader._audio_buffer) >= 16000

        steps = list(reader.iterate_frames(analysis_fps=2.0))
        assert len(steps) == 2
        for frame, audio_chunk, ts, idx in steps:
            assert frame.shape == (64, 64, 3)
            assert len(audio_chunk) == 8000
            # Fallback ambient noise is within reasonable bounds
            assert np.max(np.abs(audio_chunk)) < 0.1
