import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from app.exercises.curl_tracker import CurlMeasurement
from app.exercises.squat_tracker import SquatMeasurement
from app.models.pose import PoseLandmarkPoint
from app.vision.geometry import calculate_angle


class PoseModelUnavailableError(RuntimeError):
    pass


class InvalidFrameError(ValueError):
    pass


@dataclass(frozen=True)
class IncompletePose:
    landmarks: list[PoseLandmarkPoint]


class PoseAnalyzer:
    minimum_visibility = 0.35

    def __init__(self, model_path: str | Path | None = None) -> None:
        configured_path = model_path or os.getenv(
            "GYMBRO_POSE_MODEL_PATH", "models/pose_landmarker_lite.task"
        )
        self.model_path = Path(configured_path)
        self._landmarker = None

    def analyse_squat_frame(
        self,
        frame_bytes: bytes,
        captured_at: float,
    ) -> SquatMeasurement | IncompletePose | None:
        landmarks = self._detect_landmarks(frame_bytes)
        if landmarks is None:
            return None

        pose_landmark = mp.tasks.vision.PoseLandmark
        side = self._most_visible_side(
            landmarks,
            (
                (pose_landmark.LEFT_SHOULDER, pose_landmark.RIGHT_SHOULDER),
                (pose_landmark.LEFT_HIP, pose_landmark.RIGHT_HIP),
                (pose_landmark.LEFT_KNEE, pose_landmark.RIGHT_KNEE),
                (pose_landmark.LEFT_ANKLE, pose_landmark.RIGHT_ANKLE),
            ),
        )
        if side is None:
            return IncompletePose(self._pose_points(landmarks))

        shoulder, hip, knee, ankle = side
        knee_angle = calculate_angle(self._point(hip), self._point(knee), self._point(ankle))
        hip_angle = calculate_angle(self._point(shoulder), self._point(hip), self._point(knee))
        vertical_above_hip = (hip.x, hip.y - 1.0)
        forward_lean = calculate_angle(self._point(shoulder), self._point(hip), vertical_above_hip)
        return SquatMeasurement(
            knee_angle,
            hip_angle,
            forward_lean,
            captured_at,
            self._pose_points(landmarks),
        )

    def analyse_curl_frame(
        self,
        frame_bytes: bytes,
        captured_at: float,
    ) -> CurlMeasurement | IncompletePose | None:
        landmarks = self._detect_landmarks(frame_bytes)
        if landmarks is None:
            return None

        pose_landmark = mp.tasks.vision.PoseLandmark
        side_result = self._most_visible_side_with_index(
            landmarks,
            (
                (pose_landmark.LEFT_SHOULDER, pose_landmark.RIGHT_SHOULDER),
                (pose_landmark.LEFT_ELBOW, pose_landmark.RIGHT_ELBOW),
                (pose_landmark.LEFT_WRIST, pose_landmark.RIGHT_WRIST),
            ),
        )
        if side_result is None:
            return IncompletePose(self._pose_points(landmarks))

        side_index, side = side_result
        shoulder, elbow, wrist = side
        hip_id = (
            pose_landmark.LEFT_HIP
            if side_index == 0
            else pose_landmark.RIGHT_HIP
        )
        hip = landmarks[hip_id]
        elbow_angle = calculate_angle(
            self._point(shoulder),
            self._point(elbow),
            self._point(wrist),
        )
        upper_arm_angle = (
            calculate_angle(
                self._point(elbow),
                self._point(shoulder),
                self._point(hip),
            )
            if (hip.visibility or 0.0) >= self.minimum_visibility
            else None
        )
        return CurlMeasurement(
            elbow_angle,
            upper_arm_angle,
            captured_at,
            self._pose_points(landmarks),
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def _pose_landmarker(self):
        if self._landmarker is not None:
            return self._landmarker
        if not self.model_path.is_file():
            raise PoseModelUnavailableError(
                f"Pose model not found at {self.model_path}. "
                "Download pose_landmarker_lite.task first."
            )

        base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        return self._landmarker

    def _detect_landmarks(self, frame_bytes: bytes):
        encoded = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            raise InvalidFrameError("The uploaded frame is not a readable JPEG or PNG image")

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._pose_landmarker().detect(image)
        except OSError as error:
            raise PoseModelUnavailableError(
                "The pose-analysis runtime is unavailable on the server."
            ) from error
        if not result.pose_landmarks:
            return None
        return result.pose_landmarks[0]

    def _most_visible_side(self, landmarks, landmark_pairs):
        result = self._most_visible_side_with_index(landmarks, landmark_pairs)
        return result[1] if result is not None else None

    def _most_visible_side_with_index(self, landmarks, landmark_pairs):
        sides = tuple(
            (
                side_index,
                tuple(landmarks[pair[side_index]] for pair in landmark_pairs),
            )
            for side_index in range(2)
        )
        visible_sides = [
            side
            for side in sides
            if min(landmark.visibility or 0.0 for landmark in side[1])
            >= self.minimum_visibility
        ]
        if not visible_sides:
            return None
        return max(
            visible_sides,
            key=lambda side: sum(item.visibility or 0.0 for item in side[1]),
        )

    @staticmethod
    def _pose_points(landmarks) -> list[PoseLandmarkPoint]:
        pose_landmark = mp.tasks.vision.PoseLandmark
        selected = (
            pose_landmark.NOSE,
            pose_landmark.LEFT_SHOULDER,
            pose_landmark.RIGHT_SHOULDER,
            pose_landmark.LEFT_ELBOW,
            pose_landmark.RIGHT_ELBOW,
            pose_landmark.LEFT_WRIST,
            pose_landmark.RIGHT_WRIST,
            pose_landmark.LEFT_HIP,
            pose_landmark.RIGHT_HIP,
            pose_landmark.LEFT_KNEE,
            pose_landmark.RIGHT_KNEE,
            pose_landmark.LEFT_ANKLE,
            pose_landmark.RIGHT_ANKLE,
            pose_landmark.LEFT_HEEL,
            pose_landmark.RIGHT_HEEL,
            pose_landmark.LEFT_FOOT_INDEX,
            pose_landmark.RIGHT_FOOT_INDEX,
        )
        return [
            PoseLandmarkPoint(
                name=landmark_id.name,
                x=max(0.0, min(1.0, float(landmarks[landmark_id].x))),
                y=max(0.0, min(1.0, float(landmarks[landmark_id].y))),
                visibility=max(
                    0.0,
                    min(1.0, float(landmarks[landmark_id].visibility or 0.0)),
                ),
            )
            for landmark_id in selected
        ]

    @staticmethod
    def _point(landmark) -> tuple[float, float]:
        return landmark.x, landmark.y
