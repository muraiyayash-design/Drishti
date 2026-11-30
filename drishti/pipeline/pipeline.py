"""
DRISHTI Pipeline — End-to-End Multimodal Observation Pipeline.
Milestone 2.5 Implementation.

Connects:
Image Frames + Audio Chunks -> Feature Extractors -> Rule Engine -> SQLite Ledger

ETHICAL CHARTER & CONSTRAINTS:
- Transforms synchronized raw sensor data (pixels and PCM audio) into discrete numerical telemetry in RAM.
- Pixels and audio buffers are discarded immediately after feature extraction.
- ZERO raw image, video, or audio storage on disk or memory.
- ZERO facial recognition, identity tracking, or biometric storage.
- ZERO emotional, engagement, or attentiveness inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union
import numpy as np

from drishti.audio.extractor import AcousticFeatureExtractor
from drishti.core.types import AcousticFrame, DataSource, PoseFrame
from drishti.engine.rules import ActivityCategory, evaluate_classroom_activity
from drishti.storage.ledger import ClassificationRecord, SessionLedger, SessionRecord
from drishti.vision.extractor import VisualFeatureExtractor


@dataclass(frozen=True)
class PipelineStepResult:
    """
    Immutable outcome of a single synchronized multimodal observation step.
    
    Contains the extracted telemetry vectors and the persisted classification record.
    """
    session_id: str
    timestamp_seconds: float
    frame_index: int
    activity_category: ActivityCategory
    pose_frame: PoseFrame
    acoustic_frame: AcousticFrame
    record: ClassificationRecord


class ObservationPipeline:
    """
    Multimodal Classroom Observation Pipeline.
    
    Coordinates the ingestion of synchronized image frames and audio chunks,
    executes visual and acoustic feature extraction, deterministically classifies
    the observable pedagogical activity, and commits the result to the local SQLite ledger.
    """

    def __init__(
        self,
        session_id: str,
        ledger: Union[SessionLedger, str, Path],
        visual_extractor: Optional[VisualFeatureExtractor] = None,
        acoustic_extractor: Optional[AcousticFeatureExtractor] = None,
        title: str = "",
        data_source: DataSource = DataSource.HARDWARE_SENSOR,
    ) -> None:
        """
        Initializes an ObservationPipeline instance bound to a specific session ID.

        Parameters:
            session_id (str): Unique session identifier.
            ledger (SessionLedger | str | Path): Existing ledger instance or file path to SQLite database.
            visual_extractor (VisualFeatureExtractor, optional): Custom visual extractor or None for default.
            acoustic_extractor (AcousticFeatureExtractor, optional): Custom acoustic extractor or None for default.
            title (str): Descriptive session title.
            data_source (DataSource): Origin provenance tag (default: HARDWARE_SENSOR).

        Raises:
            TypeError: If session_id or arguments have invalid types.
            ValueError: If session_id is empty or whitespace only.
        """
        if not isinstance(session_id, str):
            raise TypeError(f"session_id must be str, got {type(session_id).__name__}")
        clean_id = session_id.strip()
        if not clean_id:
            raise ValueError("session_id cannot be empty or whitespace only")
        self.session_id = clean_id
        self.data_source = data_source if isinstance(data_source, DataSource) else DataSource(data_source)

        # Validate extractors before database connection
        if visual_extractor is not None and not isinstance(visual_extractor, VisualFeatureExtractor):
            raise TypeError(f"visual_extractor must be VisualFeatureExtractor, got {type(visual_extractor).__name__}")
        if acoustic_extractor is not None and not isinstance(acoustic_extractor, AcousticFeatureExtractor):
            raise TypeError(f"acoustic_extractor must be AcousticFeatureExtractor, got {type(acoustic_extractor).__name__}")

        # Initialize or attach SessionLedger
        if isinstance(ledger, SessionLedger):
            self.ledger = ledger
            self._owns_ledger = False
        elif isinstance(ledger, (str, Path)):
            self.ledger = SessionLedger(ledger)
            self._owns_ledger = True
        else:
            raise TypeError(f"ledger must be SessionLedger, str, or Path, got {type(ledger).__name__}")

        try:
            # Ensure session exists in ledger
            existing_session = self.ledger.get_session(self.session_id)
            if existing_session is None:
                self._session_record = self.ledger.create_session(
                    session_id=self.session_id,
                    title=title if title else f"Observation Session {self.session_id}",
                    data_source=self.data_source,
                )
            else:
                self._session_record = existing_session

            # Attach or initialize extractors
            if visual_extractor is not None:
                self.visual_extractor = visual_extractor
                self._owns_visual = False
            else:
                self.visual_extractor = VisualFeatureExtractor()
                self._owns_visual = True

            if acoustic_extractor is not None:
                self.acoustic_extractor = acoustic_extractor
                self._owns_acoustic = False
            else:
                self.acoustic_extractor = AcousticFeatureExtractor()
                self._owns_acoustic = True
        except Exception:
            if self._owns_ledger and hasattr(self, "ledger") and self.ledger:
                self.ledger.close()
            raise

        self._frame_counter = 0

    @property
    def session(self) -> SessionRecord:
        """Returns the active session metadata record."""
        return self._session_record

    def process_frame(
        self,
        image: np.ndarray,
        audio_chunk: np.ndarray,
        timestamp_seconds: float,
        frame_index: Optional[int] = None,
        sample_rate: Optional[int] = None,
    ) -> PipelineStepResult:
        """
        Executes a single end-to-end observation cycle on synchronized sensor inputs:
        1. Validates inputs and timestamps.
        2. Extracts PoseFrame via VisualFeatureExtractor.
        3. Extracts AcousticFrame via AcousticFeatureExtractor.
        4. Evaluates classroom activity via evaluate_classroom_activity().
        5. Persists the classification in the local SQLite ledger.
        6. Immediately discards the raw image and audio arrays.

        Parameters:
            image (np.ndarray): HxWx3 BGR/RGB image array or HxW grayscale uint8 array.
            audio_chunk (np.ndarray): 1D float/int16 array or 2D stereo array.
            timestamp_seconds (float): Synchronized timestamp offset in seconds (>= 0.0).
            frame_index (int, optional): Monotonic frame index. Auto-increments if None.
            sample_rate (int, optional): Audio sampling rate in Hz.

        Returns:
            PipelineStepResult: Complete step result containing extracted frames, category, and record.

        Raises:
            TypeError: If image or audio_chunk are not numpy arrays, or types are invalid.
            ValueError: If inputs or timestamps violate domain constraints.
        """
        # Validate inputs
        if not isinstance(image, np.ndarray):
            raise TypeError(f"image must be np.ndarray, got {type(image).__name__}")
        if not isinstance(audio_chunk, np.ndarray):
            raise TypeError(f"audio_chunk must be np.ndarray, got {type(audio_chunk).__name__}")

        if not isinstance(timestamp_seconds, (int, float)):
            raise TypeError(f"timestamp_seconds must be a number, got {type(timestamp_seconds).__name__}")
        ts = float(timestamp_seconds)
        if math.isnan(ts) or math.isinf(ts) or ts < 0.0:
            raise ValueError(f"timestamp_seconds must be non-negative finite float, got {ts}")

        if frame_index is not None:
            if not isinstance(frame_index, int) or frame_index < 0:
                raise ValueError(f"frame_index must be non-negative integer, got {frame_index}")
            idx = frame_index
        else:
            idx = self._frame_counter

        # 1. Feature Extraction (Visual)
        pose_frame = self.visual_extractor.extract_pose_frame(
            image=image,
            timestamp_seconds=ts,
            frame_index=idx,
        )

        # 2. Feature Extraction (Acoustic)
        acoustic_frame = self.acoustic_extractor.extract_acoustic_frame(
            audio_chunk=audio_chunk,
            sample_rate=sample_rate,
            timestamp_seconds=ts,
            frame_index=idx,
        )

        # 3. Rule-Based Pedagogical Classification
        category = evaluate_classroom_activity(pose_frame, acoustic_frame)

        # 4. SQLite Ledger Storage
        record = self.ledger.record_classification(
            session_id=self.session_id,
            timestamp_seconds=ts,
            activity_category=category,
            data_source=self.data_source,
        )

        self._frame_counter = idx + 1

        return PipelineStepResult(
            session_id=self.session_id,
            timestamp_seconds=ts,
            frame_index=idx,
            activity_category=category,
            pose_frame=pose_frame,
            acoustic_frame=acoustic_frame,
            record=record,
        )

    def get_history(
        self,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> List[ClassificationRecord]:
        """
        Retrieves chronological classification history for this pipeline's session.
        """
        return self.ledger.get_session_classifications(
            session_id=self.session_id,
            start_time=start_time,
            end_time=end_time,
        )

    def reset(self) -> None:
        """Resets tracking state (e.g. optical flow reference frame) and resets counter."""
        self.visual_extractor.reset()
        self._frame_counter = 0

    def close(self) -> None:
        """Closes owned extractors and database connections."""
        if self._owns_visual and self.visual_extractor:
            self.visual_extractor.close()
        if self._owns_ledger and self.ledger:
            self.ledger.close()

    def __enter__(self) -> ObservationPipeline:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
