"""Relative M/L/XL calibration from the 12 reviewed 3D pants landmarks.

The dataset currently has no manufacturer size labels.  The classifier therefore
learns three *relative* scale groups from the reviewed samples and deliberately
does not claim that they are commercial garment sizes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


SIZE_LABELS = ("M", "L", "XL")


def _point(landmarks, name):
    return np.asarray(landmarks[name]["coord_3d_mm"], dtype=np.float64)


def calculate_landmark_measurements(landmarks):
    """Return stable 3D measurements derived only from named landmarks."""
    waist_left = _point(landmarks, "waist_left")
    waist_right = _point(landmarks, "waist_right")
    crotch = _point(landmarks, "crotch")
    cuff_left_outer = _point(landmarks, "cuff_left_outer")
    cuff_left_inner = _point(landmarks, "cuff_left_inner")
    cuff_right_inner = _point(landmarks, "cuff_right_inner")
    cuff_right_outer = _point(landmarks, "cuff_right_outer")

    cuff_left_mid = 0.5 * (cuff_left_outer + cuff_left_inner)
    cuff_right_mid = 0.5 * (cuff_right_outer + cuff_right_inner)
    left_leg = float(np.linalg.norm(cuff_left_mid - crotch))
    right_leg = float(np.linalg.norm(cuff_right_mid - crotch))
    return {
        "waist_width_mm": float(np.linalg.norm(waist_left - waist_right)),
        "left_leg_length_mm": left_leg,
        "right_leg_length_mm": right_leg,
        "mean_leg_length_mm": 0.5 * (left_leg + right_leg),
        "left_cuff_width_mm": float(np.linalg.norm(cuff_left_outer - cuff_left_inner)),
        "right_cuff_width_mm": float(np.linalg.norm(cuff_right_outer - cuff_right_inner)),
        "cuff_spread_mm": float(np.linalg.norm(cuff_left_mid - cuff_right_mid)),
    }


def _kmeans_1d(values, clusters=3, iterations=100):
    values = np.asarray(values, dtype=np.float64)
    centers = np.quantile(values, np.linspace(0.2, 0.8, clusters))
    labels = np.zeros(len(values), dtype=np.int32)
    for _ in range(iterations):
        labels = np.argmin(np.abs(values[:, None] - centers[None, :]), axis=1)
        updated = np.asarray([
            values[labels == index].mean() if np.any(labels == index) else centers[index]
            for index in range(clusters)
        ])
        if np.allclose(updated, centers, atol=1e-9, rtol=0):
            break
        centers = updated
    order = np.argsort(centers)
    return centers[order]


class RelativeSizeClassifier:
    """Three-cluster relative size model fitted to reviewed landmark JSON files."""

    def __init__(self, waist_median_mm, leg_median_mm, centers, sample_count,
                 source="reviewed_landmark_dataset"):
        self.waist_median_mm = float(waist_median_mm)
        self.leg_median_mm = float(leg_median_mm)
        self.centers = np.asarray(centers, dtype=np.float64)
        self.thresholds = 0.5 * (self.centers[:-1] + self.centers[1:])
        self.sample_count = int(sample_count)
        self.source = source

    @staticmethod
    def _score(measurements, waist_median_mm, leg_median_mm):
        # Waist is the dominant pants-size signal; leg length stabilizes the
        # result when a waistband landmark is slightly displaced by a fold.
        waist_ratio = measurements["waist_width_mm"] / waist_median_mm
        leg_ratio = measurements["mean_leg_length_mm"] / leg_median_mm
        return float(0.70 * waist_ratio + 0.30 * leg_ratio)

    @classmethod
    def fit(cls, json_paths):
        measurements = []
        for path in map(Path, json_paths):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                landmarks = payload.get("landmarks", {})
                if len(landmarks) == 12:
                    measurements.append(calculate_landmark_measurements(landmarks))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        if len(measurements) < 9:
            # Neutral fallback used only when a reference collection is absent.
            return cls(320.0, 630.0, [0.90, 1.00, 1.10], len(measurements),
                       source="fallback_without_enough_reviewed_samples")

        waist = np.asarray([item["waist_width_mm"] for item in measurements])
        leg = np.asarray([item["mean_leg_length_mm"] for item in measurements])
        # Remove only gross annotation/depth outliers before fitting.
        valid = (
            (waist >= np.quantile(waist, 0.05))
            & (waist <= np.quantile(waist, 0.95))
            & (leg >= np.quantile(leg, 0.05))
            & (leg <= np.quantile(leg, 0.95))
        )
        waist_median = float(np.median(waist[valid]))
        leg_median = float(np.median(leg[valid]))
        scores = [cls._score(item, waist_median, leg_median) for item, keep in zip(measurements, valid) if keep]
        centers = _kmeans_1d(scores)
        return cls(waist_median, leg_median, centers, int(np.count_nonzero(valid)))

    def classify(self, landmarks):
        measurements = calculate_landmark_measurements(landmarks)
        score = self._score(measurements, self.waist_median_mm, self.leg_median_mm)
        group = int(np.searchsorted(self.thresholds, score, side="right"))
        distances = np.abs(self.centers - score)
        separation = max(float(np.min(np.diff(self.centers))), 1e-6)
        confidence = float(np.clip(1.0 - distances[group] / separation, 0.0, 1.0))
        return {
            "size": SIZE_LABELS[group],
            "relative_size_score": score,
            "confidence": confidence,
            "measurements": measurements,
            "calibration": self.to_dict(),
            "warning": "Phân nhóm tương đối; cần nhãn size thật để quy đổi size thương mại.",
        }

    def to_dict(self):
        return {
            "schema": "robot3t-relative-pants-size-v1",
            "labels": list(SIZE_LABELS),
            "sample_count": self.sample_count,
            "source": self.source,
            "waist_median_mm": self.waist_median_mm,
            "leg_median_mm": self.leg_median_mm,
            "cluster_centers": self.centers.tolist(),
            "decision_thresholds": self.thresholds.tolist(),
            "score_formula": "0.70*(waist/median_waist)+0.30*(mean_leg/median_leg)",
        }

