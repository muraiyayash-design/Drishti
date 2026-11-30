"""
DRISHTI Core Module — Data types and synthetic classroom generator.
"""

from drishti.core.types import (
    AcousticFrame,
    ClassroomScenario,
    ObservationModality,
    PoseFrame,
    ScenarioEvent,
    SyntheticClassroomSession,
)
from drishti.core.synthetic import (
    ClassroomSimulationConfig,
    SyntheticClassroomGenerator,
)

__all__ = [
    "PoseFrame",
    "AcousticFrame",
    "ClassroomScenario",
    "ScenarioEvent",
    "ObservationModality",
    "SyntheticClassroomSession",
    "ClassroomSimulationConfig",
    "SyntheticClassroomGenerator",
]
