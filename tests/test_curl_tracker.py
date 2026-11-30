from app.exercises.curl_tracker import (
    ELBOW_DRIFT,
    INCOMPLETE_RANGE,
    CurlMeasurement,
    CurlTracker,
)
from app.models.curl import CurlPhase
from app.models.pose import PoseLandmarkPoint


def measurement(elbow: float, captured_at: float, upper_arm: float = 8) -> CurlMeasurement:
    return CurlMeasurement(elbow, upper_arm, captured_at)


def test_counts_full_curl_and_records_tempo() -> None:
    tracker = CurlTracker("session-1", 1)

    assert tracker.update(measurement(165, 0)).phase == CurlPhase.EXTENDED
    assert tracker.update(measurement(130, 0.5)).phase == CurlPhase.CURLING
    assert tracker.update(measurement(50, 1.2)).phase == CurlPhase.CONTRACTED
    assert tracker.update(measurement(85, 1.6)).phase == CurlPhase.LOWERING
    result = tracker.update(measurement(160, 2.5))

    assert result.repetitions == 1
    assert result.phase == CurlPhase.EXTENDED
    assert tracker.summary().average_tempo_seconds == 2.0
    assert tracker.summary().completed is True


def test_does_not_count_incomplete_curl() -> None:
    tracker = CurlTracker("session-2", 1)

    for sample in [
        measurement(165, 0),
        measurement(130, 0.5),
        measurement(85, 1.0),
        measurement(105, 1.5),
        measurement(160, 2.0),
    ]:
        tracker.update(sample)

    summary = tracker.summary()
    assert summary.repetitions == 0
    assert INCOMPLETE_RANGE in summary.form_flags
    assert summary.score == 85


def test_detects_lowering_without_crashing_before_full_contraction() -> None:
    tracker = CurlTracker("session-lowering", 1)

    tracker.update(measurement(165, 0))
    tracker.update(measurement(130, 0.5))
    result = tracker.update(measurement(140, 0.9))

    assert result.phase == CurlPhase.LOWERING
    assert INCOMPLETE_RANGE in result.form_flags


def test_counts_a_full_curl_at_a_practical_camera_angle() -> None:
    tracker = CurlTracker("session-practical-range", 1)

    for sample in [
        measurement(160, 0),
        measurement(130, 0.4),
        measurement(68, 0.8),
        measurement(90, 1.2),
        measurement(152, 1.8),
    ]:
        result = tracker.update(sample)

    assert result.repetitions == 1


def test_records_elbow_drift() -> None:
    tracker = CurlTracker("session-3", 1)

    for sample in [
        measurement(165, 0),
        measurement(130, 0.5, upper_arm=35),
        measurement(50, 1.0, upper_arm=35),
        measurement(90, 1.5),
        measurement(160, 2.0),
    ]:
        tracker.update(sample)

    summary = tracker.summary()
    assert summary.repetitions == 1
    assert ELBOW_DRIFT in summary.form_flags
    assert summary.score == 90


def test_low_confidence_response_does_not_change_rep_state() -> None:
    tracker = CurlTracker("session-4", 2)

    response = tracker.pose_missing_response()

    assert response.pose_detected is False
    assert response.repetitions == 0
    assert "visible" in response.feedback


def test_requires_an_extended_arm_before_counting() -> None:
    tracker = CurlTracker("session-5", 1)

    unready = tracker.update(measurement(90, 0))
    ready = tracker.update(measurement(165, 0.5))

    assert unready.calibrated is False
    assert unready.repetitions == 0
    assert "extend" in unready.feedback
    assert ready.calibrated is True


def test_incomplete_pose_returns_landmarks_for_live_alignment() -> None:
    tracker = CurlTracker("session-partial-pose", 2)
    elbow = PoseLandmarkPoint(name="LEFT_ELBOW", x=0.5, y=0.4, visibility=0.9)

    response = tracker.pose_missing_response([elbow])

    assert response.pose_detected is True
    assert response.landmarks == [elbow]
    assert response.elbow_angle is None


def test_form_score_does_not_collapse_to_zero_after_tracking_misses() -> None:
    tracker = CurlTracker("session-score-floor", 1)
    tracker.form_flag_counts[INCOMPLETE_RANGE] = 20
    tracker.form_flag_counts[ELBOW_DRIFT] = 20

    assert tracker.summary().score == 40
