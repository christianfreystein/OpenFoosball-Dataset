from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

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

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2)


class Track:
    _next_id = 0

    def __init__(self, initial_detection: Detection, process_noise_scale_q: float = 1.0, measurement_noise_scale_r: float = 1.0):
        self.track_id = Track._next_id
        Track._next_id += 1

        self.kalman_filter = MockKalmanFilter(initial_detection.center, process_noise_scale_q, measurement_noise_scale_r)
        self.detections: list[Detection] = [initial_detection]
        self.last_detection_frame = initial_detection.frame_idx
        self.last_known_position = initial_detection.center
        self.state = "active"
        self.frames_since_last_detection = 0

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

    def get_predicted_position(self):
        return self.kalman_filter.predict()


@dataclass
class OfflineFoosballTracker:
    conf_threshold: float = 0.6
    max_lost_frames: int = 30
    min_init_detections: int = 3
    reid_proximity_thresh: float = 50
    process_noise_scale_q: float = 1.0
    measurement_noise_scale_r: float = 1.0
    max_frames_for_aggressive_reid: int = 5
    aggressive_reid_distance_factor: float = 5.0

    def __post_init__(self) -> None:
        self.aggressive_reid_distance_threshold = self.reid_proximity_thresh * self.aggressive_reid_distance_factor
        self.active_tracks: list[Track] = []
        self.terminated_tracks: list[Track] = []
        self.potential_new_tracks: list[Detection] = []
        self.frame_to_tracked_detections_map: dict[int, list[tuple[Detection, int]]] = {}
        self.all_tracks_by_id: dict[int, Track] = {}

    @staticmethod
    def euclidean_distance(p1, p2) -> float:
        return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))

    def process_video(self, all_detections_by_frame: Dict[int, List[dict]]) -> Dict[int, List[Tuple[Detection, int]]]:
        num_frames = max(all_detections_by_frame.keys()) + 1 if all_detections_by_frame else 0

        for frame_idx in tqdm(range(num_frames), desc="Processing Frames for Tracking"):
            current_frame_raw_detections = all_detections_by_frame.get(frame_idx, [])
            current_frame_detections = [
                Detection(frame_idx, d["bbox"], d["confidence"])
                for d in current_frame_raw_detections
                if d["confidence"] >= self.conf_threshold
            ]

            self.frame_to_tracked_detections_map[frame_idx] = []
            matched_detections_indices = set()

            for track in self.active_tracks:
                if track.state == "active":
                    predicted_pos = track.get_predicted_position()
                    min_dist = float("inf")
                    best_match_idx = -1

                    for i, det in enumerate(current_frame_detections):
                        if i in matched_detections_indices:
                            continue

                        dist = self.euclidean_distance(predicted_pos, det.center)
                        if dist < min_dist and dist < self.reid_proximity_thresh:
                            min_dist = dist
                            best_match_idx = i

                    if best_match_idx != -1:
                        track.add_detection(current_frame_detections[best_match_idx])
                        self.frame_to_tracked_detections_map[frame_idx].append(
                            (current_frame_detections[best_match_idx], track.track_id)
                        )
                        matched_detections_indices.add(best_match_idx)

            unmatched_detections = [
                det
                for i, det in enumerate(current_frame_detections)
                if i not in matched_detections_indices
            ]

            matched_unmatched_indices_aggressive = set()
            unmatched_detections.sort(key=lambda x: x.confidence, reverse=True)

            for track in self.active_tracks:
                if track.state == "lost" and track.frames_since_last_detection <= self.max_frames_for_aggressive_reid:
                    min_dist_aggressive_reid = float("inf")
                    best_unmatched_det_idx = -1

                    for j, unmatched_det in enumerate(unmatched_detections):
                        if j in matched_unmatched_indices_aggressive:
                            continue

                        dist = self.euclidean_distance(track.last_known_position, unmatched_det.center)
                        if dist < min_dist_aggressive_reid and dist < self.aggressive_reid_distance_threshold:
                            min_dist_aggressive_reid = dist
                            best_unmatched_det_idx = j

                    if best_unmatched_det_idx != -1:
                        track.add_detection(unmatched_detections[best_unmatched_det_idx])
                        self.frame_to_tracked_detections_map[frame_idx].append(
                            (unmatched_detections[best_unmatched_det_idx], track.track_id)
                        )
                        matched_unmatched_indices_aggressive.add(best_unmatched_det_idx)

            unmatched_detections_after_reid = [
                det
                for j, det in enumerate(unmatched_detections)
                if j not in matched_unmatched_indices_aggressive
            ]

            for track in self.active_tracks:
                if track.last_detection_frame < frame_idx:
                    track.mark_lost()
                    if track.frames_since_last_detection > self.max_lost_frames:
                        track.state = "terminated"
                        self.terminated_tracks.append(track)

            self.active_tracks = [t for t in self.active_tracks if t.state != "terminated"]

            for det in unmatched_detections_after_reid:
                self.potential_new_tracks.append(det)

            cutoff = frame_idx - (self.min_init_detections + self.max_frames_for_aggressive_reid + 5)
            self.potential_new_tracks = [d for d in self.potential_new_tracks if d.frame_idx >= cutoff]

            newly_started_tracks_indices: list[int] = []
            for i in range(len(self.potential_new_tracks)):
                current_det = self.potential_new_tracks[i]
                consecutive_count = 1
                temp_detections_for_init = [current_det]

                for j in range(i + 1, len(self.potential_new_tracks)):
                    next_det = self.potential_new_tracks[j]
                    if (
                        next_det.frame_idx == current_det.frame_idx + consecutive_count
                        and self.euclidean_distance(current_det.center, next_det.center) < 150
                    ):
                        consecutive_count += 1
                        temp_detections_for_init.append(next_det)
                    else:
                        break

                if consecutive_count >= self.min_init_detections:
                    new_track = Track(
                        temp_detections_for_init[0],
                        self.process_noise_scale_q,
                        self.measurement_noise_scale_r,
                    )
                    self.active_tracks.append(new_track)
                    self.all_tracks_by_id[new_track.track_id] = new_track

                    for k in range(1, len(temp_detections_for_init)):
                        new_track.add_detection(temp_detections_for_init[k])

                    for init_det in temp_detections_for_init:
                        if init_det.frame_idx == frame_idx:
                            self.frame_to_tracked_detections_map[frame_idx].append((init_det, new_track.track_id))

                    newly_started_tracks_indices.append(i)

            for idx in sorted(newly_started_tracks_indices, reverse=True):
                del self.potential_new_tracks[idx]

        return self.frame_to_tracked_detections_map
