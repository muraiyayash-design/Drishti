"""
DRISHTI (दृष्टि) — Multimodal Classroom Intelligence
Platform package by ZERO SYNTAX.
"""

from drishti.audio.extractor import AcousticFeatureExtractor
from drishti.engine.rules import ActivityCategory, evaluate_classroom_activity
from drishti.pipeline.pipeline import ObservationPipeline, PipelineStepResult
from drishti.storage.ledger import ClassificationRecord, SessionLedger, SessionRecord
from drishti.video.ingest import VideoStreamReader
from drishti.vision.extractor import VisualFeatureExtractor

__version__ = "0.2.6"
__author__ = "ZERO SYNTAX"

__all__ = [
    "ActivityCategory",
    "evaluate_classroom_activity",
    "ClassificationRecord",
    "SessionLedger",
    "SessionRecord",
    "VisualFeatureExtractor",
    "AcousticFeatureExtractor",
    "ObservationPipeline",
    "PipelineStepResult",
    "VideoStreamReader",
]
