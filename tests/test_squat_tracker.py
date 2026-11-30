from app.exercises.squat_tracker import (
    EXCESSIVE_FORWARD_LEAN,
    INSUFFICIENT_DEPTH,
    SquatMeasurement,
    SquatTracker,
)
from app.models.pose import PoseLandmarkPoint
from app.models.squat import SquatPhase


def measurement(knee: float, captured_at: float, lean: float = 12) -> SquatMeasurement:
    return SquatMeasurement(knee, 120, lean, captured_at)


def test_counts_full_squat_and_records_tempo() -> None:
    tracker = SquatTracker("session-1", 1)

    assert tracker.update(measurement(170, 0)).phase == SquatPhase.STANDING
    assert tracker.update(measurement(145, 0.5)).phase == SquatPhase.DESCENDING
    assert tracker.update(measurement(110, 1.0)).phase == SquatPhase.BOTTOM
    assert tracker.update(measurement(125, 1.5)).phase == SquatPhase.ASCENDING
    result = tracker.update(measurement(165, 2.5))

    assert result.repetitions == 1
    assert result.phase == SquatPhase.STANDING
    assert tracker.summary().average_tempo_seconds == 2.0
    assert tracker.summary().completed is True


def test_does_not_count_shallow_attempt() -> None:
    tracker = SquatTracker("session-2", 1)

    for sample in [
        measurement(170, 0),
        measurement(145, 0.5),
        measurement(130, 1.0),
        measurement(140, 1.5),
        measurement(165, 2.0),
    ]:
        tracker.update(sample)

    summary = tracker.summary()
    assert summary.repetitions == 0
    assert INSUFFICIENT_DEPTH in summary.form_flags
    assert summary.score == 85


def test_counts_a_controlled_squat_at_a_practical_camera_angle() -> None:
    tracker = SquatTracker("session-practical-depth", 1)

    for sample in [
        measurement(165, 0),
        measurement(145, 0.4),
        measurement(123, 0.8),
        measurement(135, 1.2),
        measurement(158, 1.8),
    ]:
        result = tracker.update(sample)

    assert result.repetitions == 1


def test_records_excessive_forward_lean() -> None:
    tracker = SquatTracker("session-3", 1)

    for sample in [
        measurement(170, 0),
        measurement(145, 0.5, lean=50),
        measurement(110, 1.0, lean=50),
        measurement(125, 1.5),
        measurement(165, 2.0),
    ]:
        tracker.update(sample)

    summary = tracker.summary()
    assert summary.repetitions == 1
    assert EXCESSIVE_FORWARD_LEAN in summary.form_flags
    assert summary.score == 92


def test_requires_a_standing_start_position_before_counting() -> None:
    tracker = SquatTracker("session-4", 1)

    unready = tracker.update(measurement(120, 0))
    ready = tracker.update(measurement(170, 0.5))

    assert unready.calibrated is False
    assert unready.repetitions == 0
    assert "upright" in unready.feedback
    assert ready.calibrated is True


def test_returns_detected_landmarks_for_the_camera_overlay() -> None:
    tracker = SquatTracker("session-overlay", 1)
    shoulder = PoseLandmarkPoint(
        name="LEFT_SHOULDER", x=0.42, y=0.28, visibility=0.96
    )

    response = tracker.update(SquatMeasurement(170, 165, 10, 0, [shoulder]))

    assert response.landmarks == [shoulder]


def test_incomplete_pose_returns_landmarks_for_live_alignment() -> None:
    tracker = SquatTracker("session-partial-pose", 2)
    shoulder = PoseLandmarkPoint(
        name="LEFT_SHOULDER", x=0.4, y=0.2, visibility=0.9
    )

    response = tracker.pose_missing_response([shoulder])

    assert response.pose_detected is True
    assert response.landmarks == [shoulder]
    assert response.knee_angle is None


def test_form_score_does_not_collapse_to_zero_after_tracking_misses() -> None:
    tracker = SquatTracker("session-score-floor", 1)
    tracker.form_flag_counts[INSUFFICIENT_DEPTH] = 20
    tracker.form_flag_counts[EXCESSIVE_FORWARD_LEAN] = 20

    assert tracker.summary().score == 40
