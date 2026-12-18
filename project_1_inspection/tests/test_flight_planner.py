"""Tests for FlightPlanner."""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from inspection.flight_planner import (
    FlightPlanner,
    Point3D,
    Waypoint,
    Obstacle,
    Trajectory,
)


class TestPoint3D:
    def test_distance_to_self(self):
        p = Point3D(1, 2, 3)
        assert p.distance_to(p) == 0

    def test_distance_calculation(self):
        p1 = Point3D(0, 0, 0)
        p2 = Point3D(3, 4, 0)
        assert p1.distance_to(p2) == 5.0

    def test_3d_distance(self):
        p1 = Point3D(0, 0, 0)
        p2 = Point3D(1, 2, 2)
        expected = (1 + 4 + 4) ** 0.5
        assert abs(p1.distance_to(p2) - expected) < 1e-9


class TestObstacle:
    def test_contains_point_inside(self):
        obs = Obstacle(Point3D(0, 0, 0), radius=5, height=10)
        assert obs.contains_point(Point3D(1, 1, 5)) is True

    def test_contains_point_outside_radius(self):
        obs = Obstacle(Point3D(0, 0, 0), radius=5, height=10)
        assert obs.contains_point(Point3D(6, 0, 5)) is False

    def test_contains_point_above_height(self):
        obs = Obstacle(Point3D(0, 0, 0), radius=5, height=10)
        assert obs.contains_point(Point3D(1, 1, 15)) is False


class TestFlightPlanner:
    def test_basic_route_planning(self):
        planner = FlightPlanner(grid_resolution=1.0)
        start = Point3D(0, 0, 5)
        points = [Point3D(20, 10, 10), Point3D(40, 30, 15)]
        trajectory = planner.plan_route(start, points, environment_size=(50, 50, 30))

        assert trajectory.num_waypoints > 0
        assert trajectory.total_distance > 0
        assert trajectory.total_time > 0

    def test_route_with_obstacle(self):
        planner = FlightPlanner(grid_resolution=1.0)
        planner.add_obstacle(Obstacle(Point3D(10, 10, 5), radius=3, height=10))

        start = Point3D(0, 0, 5)
        points = [Point3D(20, 20, 10)]
        trajectory = planner.plan_route(start, points, environment_size=(30, 30, 20))

        assert trajectory.num_waypoints > 0
        assert trajectory.total_distance > 0

    def test_empty_inspection_points(self):
        planner = FlightPlanner()
        start = Point3D(0, 0, 5)
        trajectory = planner.plan_route(start, [], environment_size=(10, 10, 10))
        assert trajectory.num_waypoints == 1  # Just the start
        assert trajectory.total_distance == 0

    def test_single_inspection_point(self):
        planner = FlightPlanner(grid_resolution=2.0)
        start = Point3D(0, 0, 5)
        points = [Point3D(10, 10, 10)]
        trajectory = planner.plan_route(start, points, environment_size=(20, 20, 20))

        assert trajectory.num_waypoints >= 2  # start + target

    def test_multiple_waypoints(self):
        planner = FlightPlanner(grid_resolution=2.0)
        start = Point3D(0, 0, 5)
        points = [
            Point3D(10, 0, 10),
            Point3D(20, 0, 10),
            Point3D(30, 0, 10),
        ]
        trajectory = planner.plan_route(start, points, environment_size=(40, 10, 20))

        assert trajectory.num_waypoints > 3
        assert trajectory.total_distance > 20  # At least 20m total

    def test_waypoint_properties(self):
        planner = FlightPlanner()
        start = Point3D(0, 0, 5)
        points = [Point3D(10, 10, 10)]
        trajectory = planner.plan_route(start, points, environment_size=(20, 20, 20))

        for wp in trajectory.waypoints:
            assert isinstance(wp, Waypoint)
            assert wp.altitude >= 0
            assert wp.speed > 0
