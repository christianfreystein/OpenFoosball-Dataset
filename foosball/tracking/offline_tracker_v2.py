from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm


class MockKalmanFilter:
    def __init__(self, initial_position, process_noise_scale_q: float = 1.0, measurement_noise_scale_r: float = 1.0):
        self.state = np.array([initial_position[0], initial_position[1], 0.0, 0.0])
        self.P = np.eye(4) * 100.0

        self.F = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        )

        self.H = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ]
        )

        self.Q = np.eye(4) * process_noise_scale_q
        self.Q[0, 0] = self.Q[1, 1] = process_noise_scale_q * 0.5
        self.Q[2, 2] = self.Q[3, 3] = process_noise_scale_q * 1.0

        self.R = np.eye(2) * measurement_noise_scale_r

    def predict(self):
        self.state = np.dot(self.F, self.state)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        return self.state[0:2]

    def update(self, measurement):
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))

        y = measurement - np.dot(self.H, self.state)
        self.state = self.state + np.dot(K, y)

        I = np.eye(self.state.shape[0])
        self.P = np.dot((I - np.dot(K, self.H)), self.P)

        return self.state[0:2]


@dataclass
class Detection:
    frame_idx: int
    bbox: list[int]
    confidence: float
    cls: int

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2)


class Track:
    _next_id = 0

    def __init__(
        self,
        initial_detection: Detection,
        process_noise_scale_q: float = 1.0,
        measurement_noise_scale_r: float = 1.0,
    ):
        self.track_id = Track._next_id
        Track._next_id += 1

        self.kalman_filter = MockKalmanFilter(initial_detection.center, process_noise_scale_q, measurement_noise_scale_r)
        self.detections: list[Detection] = [initial_detection]
        self.last_detection_frame = initial_detection.frame_idx
        self.last_known_position = initial_detection.center
        self.state = "active"
        self.frames_since_last_detection = 0
        self._last_predicted_frame: Optional[int] = None
        self._last_predicted_position: Optional[tuple[float, float]] = None

    def add_detection(self, detection: Detection) -> None:
        self.detections.append(detection)
        self.kalman_filter.update(np.array(detection.center))
        self.last_detection_frame = detection.frame_idx
        self.last_known_position = detection.center
        self.frames_since_last_detection = 0
        self.state = "active"

    def mark_lost(self) -> None:
        self.frames_since_last_detection += 1
        self.kalman_filter.predict()
        self.state = "lost"

    def get_predicted_position(self, frame_idx: int) -> tuple[float, float]:
        if self._last_predicted_frame == frame_idx and self._last_predicted_position is not None:
            return self._last_predicted_position

        p = self.kalman_filter.predict()
        self._last_predicted_frame = frame_idx
        self._last_predicted_position = (float(p[0]), float(p[1]))
        return self._last_predicted_position


@dataclass
class _InitTracklet:
    detections: list[Detection]

    @property
    def last(self) -> Detection:
        return self.detections[-1]

    @property
    def first(self) -> Detection:
        return self.detections[0]


@dataclass
class _FastHotspot:
    center: tuple[float, float]
    last_frame: int
    repeat_count: int
    suppress_until_frame: int


@dataclass
class OfflineFoosballTrackerV2:
    # Backward compatible knob used as a default for both classes
    conf_threshold: float = 0.6

    # Optional per-class confidence thresholds
    conf_threshold_ball: Optional[float] = None
    conf_threshold_fast: Optional[float] = None

    # Tracking lifecycle
    max_lost_frames: int = 30
    max_reid_frames: int = 30

    # Association gating (in pixels)
    reid_proximity_thresh_ball: float = 60.0
    reid_proximity_thresh_fast: float = 180.0

    # Track start (trajectory gating)
    min_init_detections: int = 4
    max_init_jump: float = 150.0
    min_init_displacement: float = 25.0

    # Suppress static false positives
    static_radius: float = 12.0
    static_max_displacement: float = 12.0

    fast_false_positive_radius: float = 10.0
    fast_false_positive_min_repeats: int = 2
    fast_false_positive_max_frame_gap: int = 10
    fast_false_positive_suppress_frames: int = 120

    fast_reid_recent_fast_window: int = 15
    reid_proximity_thresh_fast_when_prev_slow: Optional[float] = None

    high_conf_static_ball_conf: float = 0.9
    high_conf_static_ball_min_detections: int = 3

    # Kalman params
    process_noise_scale_q: float = 50.0
    measurement_noise_scale_r: float = 0.2

    # Whether to allow more than one simultaneous track (training mode)
    allow_multiple_balls: bool = True

    def __post_init__(self) -> None:
        if self.conf_threshold_ball is None:
            self.conf_threshold_ball = self.conf_threshold
        if self.conf_threshold_fast is None:
            self.conf_threshold_fast = self.conf_threshold

        if self.reid_proximity_thresh_fast_when_prev_slow is None:
            self.reid_proximity_thresh_fast_when_prev_slow = self.reid_proximity_thresh_ball

        self.active_tracks: list[Track] = []
        self.terminated_tracks: list[Track] = []
        self.frame_to_tracked_detections_map: dict[int, list[tuple[Detection, int]]] = {}
        self.all_tracks_by_id: dict[int, Track] = {}

        self._init_tracklets: list[_InitTracklet] = []
        self._fast_hotspots: list[_FastHotspot] = []

    @staticmethod
    def euclidean_distance(p1, p2) -> float:
        return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))

    def _conf_threshold_for_cls(self, cls_id: int) -> float:
        if cls_id == 0:
            return float(self.conf_threshold_ball)
        if cls_id == 1:
            return float(self.conf_threshold_fast)
        return float("inf")

    def _reid_threshold_for_cls(self, cls_id: int) -> float:
        if cls_id == 0:
            return self.reid_proximity_thresh_ball
        if cls_id == 1:
            return self.reid_proximity_thresh_fast
        return 0.0

    def _is_tracklet_static(self, tracklet: _InitTracklet) -> bool:
        if len(tracklet.detections) < 2:
            return True

        p0 = tracklet.first.center
        p1 = tracklet.last.center
        displacement = self.euclidean_distance(p0, p1)

        max_step = 0.0
        for i in range(1, len(tracklet.detections)):
            max_step = max(max_step, self.euclidean_distance(tracklet.detections[i - 1].center, tracklet.detections[i].center))

        return displacement <= self.static_max_displacement and max_step <= self.static_radius

    def _tracklet_is_viable_new_track(self, tracklet: _InitTracklet) -> bool:
        if (
            tracklet.detections
            and all(d.cls == 0 for d in tracklet.detections)
            and max(d.confidence for d in tracklet.detections) >= self.high_conf_static_ball_conf
            and len(tracklet.detections) >= self.high_conf_static_ball_min_detections
            and self._is_tracklet_static(tracklet)
        ):
            return True

        if len(tracklet.detections) < self.min_init_detections:
            return False

        p0 = tracklet.first.center
        p1 = tracklet.last.center
        displacement = self.euclidean_distance(p0, p1)
        if displacement < self.min_init_displacement:
            return False

        max_step = 0.0
        for i in range(1, len(tracklet.detections)):
            max_step = max(max_step, self.euclidean_distance(tracklet.detections[i - 1].center, tracklet.detections[i].center))
        if max_step > self.max_init_jump:
            return False

        if self._is_tracklet_static(tracklet):
            return False

        return True

    def _track_has_recent_fast(self, track: Track, frame_idx: int) -> bool:
        # If we have seen cls=1 recently for this track, then allowing a fast-ball association makes sense.
        # Otherwise, a lone cls=1 elsewhere during an occlusion is often a false positive.
        for det in reversed(track.detections):
            if frame_idx - det.frame_idx > self.fast_reid_recent_fast_window:
                break
            if det.cls == 1:
                return True
        return False

    def _threshold_for_track_and_det(self, track: Track, det: Detection) -> float:
        if det.cls != 1:
            return self._reid_threshold_for_cls(det.cls)

        if self._track_has_recent_fast(track, det.frame_idx):
            return self._reid_threshold_for_cls(det.cls)

        # Track was recently slow/static, so only accept a fast-class detection if it is basically at the
        # expected location (likely just a misclassification, not a shot across the table).
        return float(self.reid_proximity_thresh_fast_when_prev_slow)

    def _filter_fast_false_positives(self, frame_idx: int, detections: list[Detection]) -> list[Detection]:
        # Rule: repeated cls=1 detections in (almost) the same spot are physically impossible and are treated
        # as false positives. Once a hotspot is detected, suppress it for a while.
        if not detections:
            return detections

        pruned_hotspots: list[_FastHotspot] = []
        for hs in self._fast_hotspots:
            if frame_idx <= hs.suppress_until_frame or frame_idx - hs.last_frame <= self.fast_false_positive_max_frame_gap:
                pruned_hotspots.append(hs)
        self._fast_hotspots = pruned_hotspots

        filtered: list[Detection] = []

        for det in detections:
            if det.cls != 1:
                filtered.append(det)
                continue

            suppressed = False
            for hs in self._fast_hotspots:
                if frame_idx <= hs.suppress_until_frame and self.euclidean_distance(det.center, hs.center) <= self.fast_false_positive_radius:
                    suppressed = True
                    break
            if suppressed:
                continue

            best_hs: Optional[_FastHotspot] = None
            best_dist = float("inf")
            for hs in self._fast_hotspots:
                if frame_idx - hs.last_frame > self.fast_false_positive_max_frame_gap:
                    continue
                dist = self.euclidean_distance(det.center, hs.center)
                if dist <= self.fast_false_positive_radius and dist < best_dist:
                    best_hs = hs
                    best_dist = dist

            if best_hs is None:
                self._fast_hotspots.append(
                    _FastHotspot(
                        center=det.center,
                        last_frame=frame_idx,
                        repeat_count=1,
                        suppress_until_frame=-1,
                    )
                )
                filtered.append(det)
                continue

            best_hs.repeat_count += 1
            best_hs.last_frame = frame_idx
            w = float(best_hs.repeat_count)
            best_hs.center = ((best_hs.center[0] * (w - 1.0) + det.center[0]) / w, (best_hs.center[1] * (w - 1.0) + det.center[1]) / w)

            if best_hs.repeat_count >= self.fast_false_positive_min_repeats:
                best_hs.suppress_until_frame = max(best_hs.suppress_until_frame, frame_idx + self.fast_false_positive_suppress_frames)
                continue

            filtered.append(det)

        return filtered

    def _associate_to_existing_tracks(self, frame_idx: int, detections: list[Detection]) -> set[int]:
        matched_indices: set[int] = set()

        for track in self.active_tracks:
            if track.state != "active":
                continue

            predicted = track.get_predicted_position(frame_idx)
            best_i = -1
            best_dist = float("inf")
            best_cls_priority = 10
            best_conf = -1.0

            for i, det in enumerate(detections):
                if i in matched_indices:
                    continue

                dist = self.euclidean_distance(predicted, det.center)
                thresh = self._threshold_for_track_and_det(track, det)
                if dist > thresh:
                    continue

                cls_priority = 0 if det.cls == 0 else 1
                if dist < best_dist:
                    best_i = i
                    best_dist = dist
                    best_cls_priority = cls_priority
                    best_conf = det.confidence
                elif dist == best_dist:
                    if cls_priority < best_cls_priority or (cls_priority == best_cls_priority and det.confidence > best_conf):
                        best_i = i
                        best_dist = dist
                        best_cls_priority = cls_priority
                        best_conf = det.confidence

            if best_i != -1:
                det = detections[best_i]
                track.add_detection(det)
                self.frame_to_tracked_detections_map[frame_idx].append((det, track.track_id))
                matched_indices.add(best_i)

        return matched_indices

    def _associate_to_lost_tracks(self, frame_idx: int, detections: list[Detection], matched_indices: set[int]) -> set[int]:
        # Re-identification: only allow matching to recently lost tracks and only within proximity.
        # This intentionally avoids any "teleporting" behavior.
        for track in self.active_tracks:
            if track.state != "lost":
                continue
            if track.frames_since_last_detection > self.max_reid_frames:
                continue

            best_i = -1
            best_dist = float("inf")
            best_cls_priority = 10
            best_conf = -1.0

            for i, det in enumerate(detections):
                if i in matched_indices:
                    continue

                dist = self.euclidean_distance(track.last_known_position, det.center)
                thresh = self._threshold_for_track_and_det(track, det)
                if dist > thresh:
                    continue

                cls_priority = 0 if det.cls == 0 else 1
                if dist < best_dist:
                    best_i = i
                    best_dist = dist
                    best_cls_priority = cls_priority
                    best_conf = det.confidence
                elif dist == best_dist:
                    if cls_priority < best_cls_priority or (cls_priority == best_cls_priority and det.confidence > best_conf):
                        best_i = i
                        best_dist = dist
                        best_cls_priority = cls_priority
                        best_conf = det.confidence

            if best_i != -1:
                det = detections[best_i]
                track.add_detection(det)
                self.frame_to_tracked_detections_map[frame_idx].append((det, track.track_id))
                matched_indices.add(best_i)

        return matched_indices

    def _update_lost_and_terminate(self, frame_idx: int) -> None:
        still_active: list[Track] = []

        for track in self.active_tracks:
            if track.last_detection_frame < frame_idx:
                track.mark_lost()

            if track.frames_since_last_detection > self.max_lost_frames:
                track.state = "terminated"
                self.terminated_tracks.append(track)
            else:
                still_active.append(track)

        self.active_tracks = [t for t in still_active if t.state != "terminated"]

    def _update_init_tracklets(self, frame_idx: int, unmatched: list[Detection]) -> None:
        next_tracklets: list[_InitTracklet] = []
        used: set[int] = set()

        for trk in self._init_tracklets:
            if trk.last.frame_idx != frame_idx - 1:
                continue

            best_j = -1
            best_dist = float("inf")
            for j, det in enumerate(unmatched):
                if j in used:
                    continue

                dist = self.euclidean_distance(trk.last.center, det.center)
                if dist <= self.max_init_jump and dist < best_dist:
                    best_dist = dist
                    best_j = j

            if best_j != -1:
                trk.detections.append(unmatched[best_j])
                used.add(best_j)
            next_tracklets.append(trk)

        for j, det in enumerate(unmatched):
            if j in used:
                continue
            next_tracklets.append(_InitTracklet(detections=[det]))

        self._init_tracklets = next_tracklets

    def _start_new_tracks_from_tracklets(self, frame_idx: int) -> None:
        started_tracklets: list[_InitTracklet] = []

        for trk in self._init_tracklets:
            if not self._tracklet_is_viable_new_track(trk):
                continue

            if not self.allow_multiple_balls:
                has_recent_track = any(
                    t.state == "active" or (t.state == "lost" and t.frames_since_last_detection <= self.max_reid_frames)
                    for t in self.active_tracks
                )
                if has_recent_track:
                    continue

            new_track = Track(trk.first, self.process_noise_scale_q, self.measurement_noise_scale_r)
            self.active_tracks.append(new_track)
            self.all_tracks_by_id[new_track.track_id] = new_track

            for det in trk.detections[1:]:
                new_track.add_detection(det)
                if det.frame_idx == frame_idx:
                    self.frame_to_tracked_detections_map[frame_idx].append((det, new_track.track_id))

            started_tracklets.append(trk)

        if started_tracklets:
            started_ids = {id(t) for t in started_tracklets}
            self._init_tracklets = [t for t in self._init_tracklets if id(t) not in started_ids]

    def process_video(self, all_detections_by_frame: Dict[int, List[dict]]) -> Dict[int, List[Tuple[Detection, int]]]:
        num_frames = max(all_detections_by_frame.keys()) + 1 if all_detections_by_frame else 0

        for frame_idx in tqdm(range(num_frames), desc="Processing Frames for Tracking"):
            raw = all_detections_by_frame.get(frame_idx, [])

            detections: list[Detection] = []
            for d in raw:
                cls_id = int(d.get("cls", 0))
                conf = float(d.get("confidence", 0.0))
                if conf < self._conf_threshold_for_cls(cls_id):
                    continue

                detections.append(Detection(frame_idx, list(d["bbox"]), conf, cls_id))

            detections.sort(key=lambda x: x.confidence, reverse=True)
            detections = self._filter_fast_false_positives(frame_idx, detections)

            self.frame_to_tracked_detections_map[frame_idx] = []

            matched = self._associate_to_existing_tracks(frame_idx, detections)

            matched = self._associate_to_lost_tracks(frame_idx, detections, matched)

            unmatched = [det for i, det in enumerate(detections) if i not in matched]

            self._update_lost_and_terminate(frame_idx)

            self._update_init_tracklets(frame_idx, unmatched)

            self._start_new_tracks_from_tracklets(frame_idx)

        return self.frame_to_tracked_detections_map
