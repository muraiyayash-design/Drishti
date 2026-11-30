"""
DRISHTI Vision — Optical Flow & MediaPipe Pose Feature Extraction.
Milestone 2.4 Implementation.

Extracts anonymous classroom kinematic vectors and collective motion density
from raw video frames using OpenCV and MediaPipe PoseLandmarker.

STRICT PRIVACY GUARANTEES:
- Converts visual frames into numerical posture telemetry and immediately discards pixels.
- ZERO image or video persistence to disk or long-term memory.
- ZERO facial recognition, identity matching, or biometrics.
- ZERO emotional, engagement, or attentiveness inference.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union
import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options

from drishti.core.types import DataSource, PoseFrame, SubjectPoseVector


# Default path for official MediaPipe Pose Landmarker task bundle
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_lite.task"


class VisualFeatureExtractor:
    """
    Visual feature extraction pipeline for classroom observation.
    
    Extracts:
    1. Optical flow motion density across the room via OpenCV.
    2. Head orientation angles (pitch, yaw, roll) and torso verticality via MediaPipe.
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        max_occupants: int = 24,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.max_occupants = max_occupants
        self._prev_gray: Optional[np.ndarray] = None
        self._landmarker: Optional[vision.PoseLandmarker] = None
        self._init_landmarker()

    def _init_landmarker(self) -> None:
        """Initializes the MediaPipe PoseLandmarker if the model asset is present."""
        if self.model_path and self.model_path.is_file():
            try:
                options = vision.PoseLandmarkerOptions(
                    base_options=base_options.BaseOptions(model_asset_path=str(self.model_path)),
                    running_mode=vision.RunningMode.IMAGE,
                    num_poses=self.max_occupants,
                    min_pose_detection_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                )
                self._landmarker = vision.PoseLandmarker.create_from_options(options)
            except (Exception, OSError):
                # Graceful fallback: If native graphics libraries (e.g. libEGL) are missing in headless containers,
                # continue with optical flow motion density without crashing the observation pipeline.
                self._landmarker = None

    def close(self) -> None:
        """Releases underlying MediaPipe detector resources."""
        if self._landmarker:
            self._landmarker.close()
            self._landmarker = None
        self._prev_gray = None

    def __enter__(self) -> VisualFeatureExtractor:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def reset(self) -> None:
        """Resets sequential tracking state (e.g. optical flow reference frame)."""
        self._prev_gray = None

    def _compute_motion_density(self, gray: np.ndarray) -> float:
        """
        Computes room-wide normalized motion density [0.0, 1.0] using Farneback optical flow.
        """
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray.copy()
            return 0.0

        # Compute dense optical flow
        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray, None,
            pyr_scale=0.5, levels=2, winsize=15,
            iterations=2, poly_n=5, poly_sigma=1.1, flags=0
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        # Update reference frame
        self._prev_gray = gray.copy()

        # Mean pixel motion magnitude normalized to typical classroom range (0-20 px -> 0.0-1.0)
        mean_mag = float(np.mean(mag))
        motion_density = float(np.clip(mean_mag / 15.0, 0.0, 1.0))
        return motion_density

    def extract_pose_frame(
        self,
        image: np.ndarray,
        timestamp_seconds: float,
        frame_index: int = 0,
    ) -> PoseFrame:
        """
        Processes a raw image frame into a strongly-typed PoseFrame.

        Parameters:
            image (np.ndarray): HxWx3 BGR/RGB image array or HxW grayscale array (uint8).
            timestamp_seconds (float): Frame capture timestamp in seconds.
            frame_index (int): Monotonic frame sequence index.

        Returns:
            PoseFrame: Validated posture distribution and motion metrics.

        Raises:
            TypeError: If image is not a numpy array or types are invalid.
            ValueError: If image dimensions or timestamps are invalid.
        """
        if not isinstance(image, np.ndarray):
            raise TypeError(f"image must be np.ndarray, got {type(image).__name__}")
        if image.dtype != np.uint8:
            raise TypeError(f"image dtype must be uint8, got {image.dtype}")
        if image.ndim not in (2, 3):
            raise ValueError(f"image must have 2 or 3 dimensions, got ndim={image.ndim}")

        if not isinstance(timestamp_seconds, (int, float)):
            raise TypeError("timestamp_seconds must be a number")
        ts = float(timestamp_seconds)
        if math.isnan(ts) or math.isinf(ts) or ts < 0.0:
            raise ValueError(f"timestamp_seconds must be non-negative finite float, got {ts}")

        if not isinstance(frame_index, int) or frame_index < 0:
            raise ValueError(f"frame_index must be non-negative integer, got {frame_index}")

        h, w = image.shape[:2]
        if h < 16 or w < 16:
            raise ValueError(f"image resolution too small: {w}x{h}")

        # Prepare grayscale and RGB representations
        if image.ndim == 2:
            gray = image
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 1:
            gray = image[:, :, 0]
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        else:
            # Assume BGR standard from OpenCV, convert to gray & RGB
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 1. Optical Flow Collective Motion Density
        motion_density = self._compute_motion_density(gray)

        # 2. MediaPipe Pose Landmark Inference
        subject_vectors: List[SubjectPoseVector] = []
        pitches: List[float] = []
        yaws: List[float] = []
        rolls: List[float] = []

        if self._landmarker is not None:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            detection_result = self._landmarker.detect(mp_image)

            if detection_result.pose_landmarks:
                for idx, landmarks in enumerate(detection_result.pose_landmarks):
                    if idx >= self.max_occupants:
                        break

                    slot_id = f"slot_{idx + 1:02d}"

                    # Landmark indices:
                    # 0: nose, 7: left_ear, 8: right_ear
                    # 11: left_shoulder, 12: right_shoulder
                    # 23: left_hip, 24: right_hip
                    nose = landmarks[0]
                    left_ear = landmarks[7]
                    right_ear = landmarks[8]
                    left_shoulder = landmarks[11]
                    right_shoulder = landmarks[12]
                    left_hip = landmarks[23]
                    right_hip = landmarks[24]

                    # Midpoints
                    shoulder_mid_x = (left_shoulder.x + right_shoulder.x) * 0.5
                    shoulder_mid_y = (left_shoulder.y + right_shoulder.y) * 0.5
                    ear_mid_x = (left_ear.x + right_ear.x) * 0.5
                    ear_mid_y = (left_ear.y + right_ear.y) * 0.5

                    # Head Pitch (Down/Up tilt in degrees):
                    # In normalized coordinates (0,0 is top-left), nose above shoulder is negative Y.
                    # As head bows down, nose moves closer to or below shoulder level.
                    dy_neck = shoulder_mid_y - ear_mid_y  # positive when upright
                    dx_neck = ear_mid_x - shoulder_mid_x
                    neck_dist = math.hypot(dx_neck, dy_neck)
                    if neck_dist > 1e-4:
                        # Angle from vertical upright (0 deg = straight upright, negative = pitched down)
                        pitch_rad = math.atan2(dy_neck, math.sqrt(dx_neck**2 + (landmarks[0].z - landmarks[11].z)**2 + 1e-6))
                        # Scale to degrees: upright ≈ 0°, reading desk ≈ -25°
                        head_pitch = float(np.clip((pitch_rad - (math.pi / 2)) * (180.0 / math.pi) * 1.5, -90.0, 90.0))
                    else:
                        head_pitch = 0.0

                    # Head Yaw (Left/Right rotation in degrees):
                    # Lateral nose offset relative to ear center
                    ear_span = math.hypot(right_ear.x - left_ear.x, right_ear.y - left_ear.y)
                    if ear_span > 1e-4:
                        yaw_offset = (nose.x - ear_mid_x) / ear_span
                        head_yaw = float(np.clip(yaw_offset * 90.0, -90.0, 90.0))
                    else:
                        head_yaw = 0.0

                    # Head Roll (Lateral tilt in degrees):
                    dx_ears = right_ear.x - left_ear.x
                    dy_ears = right_ear.y - left_ear.y
                    head_roll = float(np.clip(math.atan2(dy_ears, dx_ears) * (180.0 / math.pi), -90.0, 90.0))

                    # Torso Upright Ratio [0.0, 1.0]:
                    hip_mid_y = (left_hip.y + right_hip.y) * 0.5
                    torso_dy = abs(hip_mid_y - shoulder_mid_y)
                    torso_dx = abs((left_hip.x + right_hip.x)*0.5 - shoulder_mid_x)
                    torso_len = math.hypot(torso_dx, torso_dy)
                    torso_upright = float(np.clip(torso_dy / (torso_len + 1e-6), 0.0, 1.0))

                    # Movement intensity for this subject: based on overall room motion
                    subject_vectors.append(SubjectPoseVector(
                        slot_id=slot_id,
                        head_pitch_deg=head_pitch,
                        head_yaw_deg=head_yaw,
                        head_roll_deg=head_roll,
                        torso_upright_ratio=torso_upright,
                        movement_intensity=motion_density,
                    ))
                    pitches.append(head_pitch)
                    yaws.append(head_yaw)
                    rolls.append(head_roll)

        occupant_count = len(subject_vectors)
        mean_pitch = float(np.mean(pitches)) if pitches else 0.0
        mean_yaw = float(np.mean(yaws)) if yaws else 0.0
        mean_roll = float(np.mean(rolls)) if rolls else 0.0

        return PoseFrame(
            timestamp_seconds=ts,
            frame_index=frame_index,
            mean_pitch_deg=float(np.clip(mean_pitch, -90.0, 90.0)),
            mean_yaw_deg=float(np.clip(mean_yaw, -90.0, 90.0)),
            mean_roll_deg=float(np.clip(mean_roll, -90.0, 90.0)),
            collective_motion_density=motion_density,
            active_occupant_count=occupant_count,
            subject_vectors=tuple(subject_vectors),
            data_source=DataSource.HARDWARE_SENSOR,
        )
