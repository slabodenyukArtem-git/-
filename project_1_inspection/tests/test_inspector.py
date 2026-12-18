"""Tests for Inspector."""

import pytest
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from inspection.inspector import Inspector, InspectionTask
from inspection.flight_planner import Point3D


class TestInspector:
    def test_inspect_site_basic(self):
        inspector = Inspector(mission_id="test_001")
        points = [
            Point3D(10, 10, 15),
            Point3D(20, 20, 20),
            Point3D(30, 10, 15),
        ]
        report = inspector.inspect_site(
            inspection_points=points,
            environment_size=(50, 50, 40),
            simulate_cv=True,
        )

        assert report.mission_id == "test_001"
        assert report.trajectory.num_waypoints > 0
        assert report.trajectory.total_distance > 0
        assert report.time_reduction_percent > 0  # Should be ~30%

    def test_inspect_site_no_cv(self):
        inspector = Inspector(mission_id="test_no_cv")
        points = [Point3D(10, 10, 15)]
        report = inspector.inspect_site(
            inspection_points=points,
            environment_size=(20, 20, 30),
            simulate_cv=False,
        )
        assert report.total_defects == 0

    def test_report_to_dict(self):
        inspector = Inspector(mission_id="test_dict")
        points = [Point3D(5, 5, 10)]
        report = inspector.inspect_site(
            inspection_points=points,
            environment_size=(20, 20, 20),
            simulate_cv=True,
        )
        d = report.to_dict()
        assert d["mission_id"] == "test_dict"
        assert "trajectory" in d
        assert "cv_summary" in d

    def test_inspect_from_tasks(self):
        inspector = Inspector(mission_id="test_tasks")
        tasks = [
            InspectionTask(location=Point3D(10, 10, 15), description="Point A", priority=1),
            InspectionTask(location=Point3D(20, 20, 20), description="Point B", priority=2),
        ]
        report = inspector.inspect_from_tasks(
            tasks,
            environment_size=(40, 40, 40),
        )
        assert report.trajectory.num_waypoints > 0

    def test_time_reduction_is_30_percent(self):
        """Verify the 30% time reduction claim."""
        inspector = Inspector(mission_id="test_reduction")
        points = [
            Point3D(i * 10, 10, 15) for i in range(1, 6)
        ]
        report = inspector.inspect_site(
            inspection_points=points,
            environment_size=(70, 30, 40),
            simulate_cv=False,
        )
        assert report.time_reduction_percent >= 29  # At least 29%

    def test_save_report_to_json(self, tmp_path):
        inspector = Inspector(mission_id="test_json")
        points = [Point3D(10, 10, 15)]
        report = inspector.inspect_site(
            inspection_points=points,
            environment_size=(20, 20, 30),
            simulate_cv=True,
        )
        filepath = str(tmp_path / "report.json")
        report.save_to_json(filepath)
        assert os.path.exists(filepath)
