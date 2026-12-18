"""Computer vision pipeline for UAV inspection tasks."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional
import numpy as np


class DefectType(Enum):
    """Types of defects that can be detected."""
    CRACK = "crack"
    CORROSION = "corrosion"
    VOID = "void"
    DEFORMATION = "deformation"
    SEAL_FAILURE = "seal_failure"


@dataclass
class DetectionResult:
    """Result of detecting a defect in a single frame."""
    defect_type: DefectType
    confidence: float
    location_x: float
    location_y: float
    severity: str  # "low", "medium", "high", "critical"
    description: str = ""

    def to_dict(self) -> dict:
        return {
            "defect_type": self.defect_type.value,
            "confidence": round(self.confidence, 4),
            "location": {"x": round(self.location_x, 2), "y": round(self.location_y, 2)},
            "severity": self.severity,
            "description": self.description,
        }


@dataclass
class DetectionResults:
    """Collection of detections from a single frame or inspection."""
    detections: List[DetectionResult] = field(default_factory=list)
    frame_id: int = 0
    processing_time_ms: float = 0.0

    @property
    def count(self) -> int:
        return len(self.detections)

    @property
    def critical_count(self) -> int:
        return sum(1 for d in self.detections if d.severity == "critical")

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "total_detections": self.count,
            "critical_detections": self.critical_count,
            "detections": [d.to_dict() for d in self.detections],
        }


class CVPipeline:
    """
    Computer vision pipeline for defect detection during UAV inspection.

    Uses simulated detection results (numpy-based) that can be replaced
    with real ONNX/Torch models in production.
    """

    SEVERITY_MAP = {
        DefectType.CRACK: ["low", "medium", "high", "critical"],
        DefectType.CORROSION: ["low", "medium", "high"],
        DefectType.VOID: ["medium", "high", "critical"],
        DefectType.DEFORMATION: ["low", "medium", "high"],
        DefectType.SEAL_FAILURE: ["low", "medium"],
    }

    DESCRIPTIONS = {
        DefectType.CRACK: "Surface crack detected",
        DefectType.CORROSION: "Corrosion pattern identified",
        DefectType.VOID: "Internal void detected",
        DefectType.DEFORMATION: "Structural deformation found",
        DefectType.SEAL_FAILURE: "Seal integrity failure detected",
    }

    def __init__(
        self,
        confidence_threshold: float = 0.5,
        seed: Optional[int] = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def process_frame(
        self,
        frame: np.ndarray,
        frame_id: int = 0,
        simulate_defects: bool = True,
        num_defects: int = 3,
    ) -> DetectionResults:
        """
        Process a single camera frame and detect defects.

        Args:
            frame: Camera frame as numpy array (H, W, 3)
            frame_id: Unique identifier for this frame
            simulate_defects: If True, simulate defect detections
            num_defects: Number of defects to simulate

        Returns:
            DetectionResults with detected defects
        """
        import time
        start_time = time.perf_counter()

        results = DetectionResults(frame_id=frame_id)

        if not simulate_defects:
            results.processing_time_ms = (time.perf_counter() - start_time) * 1000
            return results

        height, width = frame.shape[:2]

        for _ in range(num_defects):
            defect_type = random.choice(list(DefectType))
            severity_options = self.SEVERITY_MAP.get(defect_type, ["low", "medium", "high"])
            severity = random.choice(severity_options)
            confidence = random.uniform(0.6, 0.99)

            if confidence < self.confidence_threshold:
                continue

            detection = DetectionResult(
                defect_type=defect_type,
                confidence=round(confidence, 4),
                location_x=round(random.uniform(0, width), 2),
                location_y=round(random.uniform(0, height), 2),
                severity=severity,
                description=self.DESCRIPTIONS.get(defect_type, "Defect detected"),
            )
            results.detections.append(detection)

        results.processing_time_ms = (time.perf_counter() - start_time) * 1000
        return results

    def process_batch(
        self,
        frames: List[np.ndarray],
        start_frame_id: int = 0,
        simulate_defects: bool = True,
    ) -> List[DetectionResults]:
        """Process a batch of frames."""
        all_results = []
        for i, frame in enumerate(frames):
            result = self.process_frame(
                frame,
                frame_id=start_frame_id + i,
                simulate_defects=simulate_defects,
            )
            all_results.append(result)
        return all_results

    def get_summary(self, results_list: List[DetectionResults]) -> dict:
        """Get a summary of detection results across multiple frames."""
        total_detections = sum(r.count for r in results_list)
        critical_detections = sum(r.critical_count for r in results_list)
        defect_counts: dict[str, int] = {}

        for result in results_list:
            for detection in result.detections:
                dtype = detection.defect_type.value
                defect_counts[dtype] = defect_counts.get(dtype, 0) + 1

        return {
            "total_frames": len(results_list),
            "total_detections": total_detections,
            "critical_detections": critical_detections,
            "defect_type_counts": defect_counts,
            "avg_processing_time_ms": round(
                sum(r.processing_time_ms for r in results_list) / max(len(results_list), 1), 2
            ),
        }
