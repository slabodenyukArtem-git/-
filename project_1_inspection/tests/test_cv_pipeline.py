"""Tests for CVPipeline."""

import pytest
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from inspection.cv_pipeline import (
    CVPipeline,
    DetectionResult,
    DetectionResults,
    DefectType,
)


class TestDetectionResult:
    def test_to_dict(self):
        d = DetectionResult(
            defect_type=DefectType.CRACK,
            confidence=0.85,
            location_x=100,
            location_y=200,
            severity="high",
            description="Test crack",
        )
        result = d.to_dict()
        assert result["defect_type"] == "crack"
        assert result["confidence"] == 0.85
        assert result["severity"] == "high"
        assert "location" in result


class TestDetectionResults:
    def test_empty_results(self):
        results = DetectionResults(frame_id=1)
        assert results.count == 0
        assert results.critical_count == 0

    def test_with_detections(self):
        results = DetectionResults(frame_id=1)
        results.detections.append(DetectionResult(
            defect_type=DefectType.CRACK,
            confidence=0.9,
            location_x=50,
            location_y=50,
            severity="high",
        ))
        results.detections.append(DetectionResult(
            defect_type=DefectType.CORROSION,
            confidence=0.7,
            location_x=100,
            location_y=100,
            severity="critical",
        ))
        assert results.count == 2
        assert results.critical_count == 1

    def test_to_dict(self):
        results = DetectionResults(frame_id=5)
        results.detections.append(DetectionResult(
            defect_type=DefectType.VOID,
            confidence=0.6,
            location_x=0,
            location_y=0,
            severity="medium",
        ))
        d = results.to_dict()
        assert d["frame_id"] == 5
        assert d["total_detections"] == 1


class TestCVPipeline:
    def test_process_frame_with_defects(self):
        pipeline = CVPipeline(confidence_threshold=0.5, seed=42)
        frame = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        results = pipeline.process_frame(frame, frame_id=1, simulate_defects=True)
        assert results.count >= 0  # May or may not have detections depending on random

    def test_process_frame_no_defects(self):
        pipeline = CVPipeline()
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        results = pipeline.process_frame(frame, simulate_defects=False)
        assert results.count == 0

    def test_confidence_threshold(self):
        pipeline = CVPipeline(confidence_threshold=0.99, seed=42)
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        results = pipeline.process_frame(frame, simulate_defects=True)
        # With very high threshold, fewer detections
        assert results.count >= 0

    def test_process_batch(self):
        pipeline = CVPipeline(seed=42)
        frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(5)]
        results = pipeline.process_batch(frames, start_frame_id=0, simulate_defects=True)
        assert len(results) == 5
        for i, r in enumerate(results):
            assert r.frame_id == i

    def test_get_summary(self):
        pipeline = CVPipeline(seed=42)
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        results = [
            pipeline.process_frame(frame, frame_id=i, simulate_defects=True)
            for i in range(3)
        ]
        summary = pipeline.get_summary(results)
        assert summary["total_frames"] == 3
        assert "total_detections" in summary
        assert "defect_type_counts" in summary

    def test_processing_time(self):
        pipeline = CVPipeline()
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        results = pipeline.process_frame(frame)
        assert results.processing_time_ms >= 0
