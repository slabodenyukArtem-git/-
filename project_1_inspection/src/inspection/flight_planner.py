"""Flight planner with A* pathfinding for UAV inspection missions."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Point3D:
    """3D point representing a waypoint."""
    x: float
    y: float
    z: float = 0.0

    def distance_to(self, other: "Point3D") -> float:
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2) ** 0.5


@dataclass
class Waypoint:
    """A waypoint with position, altitude, and speed."""
    point: Point3D
    altitude: float
    speed: float = 5.0  # m/s
    pause_duration: float = 0.0  # seconds to hover at this point


@dataclass
class Trajectory:
    """A planned trajectory with waypoints and timing."""
    waypoints: List[Waypoint] = field(default_factory=list)
    total_distance: float = 0.0
    total_time: float = 0.0
    inspection_time: float = 0.0

    @property
    def num_waypoints(self) -> int:
        return len(self.waypoints)


@dataclass
class InspectionReport:
    """Summary of an inspection mission."""
    total_distance: float
    total_time: float
    inspection_time: float
    waypoints_count: int
    manual_time: float
    time_reduction_percent: float
    defects_found: int = 0


class Obstacle:
    """Represents an obstacle in the flight environment."""

    def __init__(self, center: Point3D, radius: float, height: float) -> None:
        self.center = center
        self.radius = radius
        self.height = height

    def contains_point(self, point: Point3D) -> bool:
        horizontal_dist = ((point.x - self.center.x) ** 2 + (point.y - self.center.y) ** 2) ** 0.5
        return horizontal_dist < self.radius and point.z < self.height


class FlightPlanner:
    """Plans inspection trajectories using A* pathfinding on a 3D grid."""

    def __init__(
        self,
        grid_resolution: float = 1.0,
        max_altitude: float = 100.0,
        default_speed: float = 5.0,
    ) -> None:
        self.grid_resolution = grid_resolution
        self.max_altitude = max_altitude
        self.default_speed = default_speed
        self.obstacles: List[Obstacle] = []

    def add_obstacle(self, obstacle: Obstacle) -> None:
        """Add an obstacle to the flight environment."""
        self.obstacles.append(obstacle)

    def _heuristic(self, a: Point3D, b: Point3D) -> float:
        """Euclidean distance heuristic for A*."""
        return a.distance_to(b)

    def _get_neighbors(self, point: Point3D, grid_size: Tuple[int, int, int]) -> List[Point3D]:
        """Get valid neighboring grid points."""
        neighbors = []
        dx, dy, dz = self.grid_resolution, self.grid_resolution, self.grid_resolution
        directions = [
            (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1),
            (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
        ]
        for ddx, ddy, ddz in directions:
            candidate = Point3D(
                x=point.x + ddx * dx,
                y=point.y + ddy * dy,
                z=point.z + ddz * dz,
            )
            if self._is_valid(candidate, grid_size):
                neighbors.append(candidate)
        return neighbors

    def _is_valid(self, point: Point3D, grid_size: Tuple[int, int, int]) -> bool:
        """Check if a point is within bounds and not inside an obstacle."""
        if point.x < 0 or point.y < 0 or point.z < 0:
            return False
        if point.x > grid_size[0] * self.grid_resolution:
            return False
        if point.y > grid_size[1] * self.grid_resolution:
            return False
        if point.z > grid_size[2] * self.grid_resolution or point.z > self.max_altitude:
            return False
        for obstacle in self.obstacles:
            if obstacle.contains_point(point):
                return False
        return True

    def plan_route(
        self,
        start: Point3D,
        inspection_points: List[Point3D],
        environment_size: Optional[Tuple[int, int, int]] = None,
    ) -> Trajectory:
        """
        Plan an inspection route visiting all inspection_points.

        Uses A* for obstacle avoidance between consecutive points,
        and nearest-neighbor heuristic for ordering inspection points.
        """
        if environment_size is None:
            all_coords = [inspection_points]
            if inspection_points:
                all_coords.append([start])
            flat = [p for sublist in all_coords for p in sublist]
            max_x = max(p.x for p in flat) + 10
            max_y = max(p.y for p in flat) + 10
            max_z = max(p.z for p in flat) + 10
            environment_size = (int(max_x), int(max_y), int(max_z))

        # Order inspection points using nearest-neighbor
        ordered_points = self._order_inspection_points(start, inspection_points)

        # Build trajectory by connecting consecutive points
        all_waypoints = [Waypoint(start, altitude=start.z, speed=self.default_speed)]
        total_distance = 0.0
        total_time = 0.0
        inspection_time = 0.0

        current = start
        for target in ordered_points:
            path = self._astar(current, target, environment_size)
            for waypoint in path:
                dist = current.distance_to(waypoint)
                total_distance += dist
                travel_time = dist / self.default_speed if self.default_speed > 0 else 0
                total_time += travel_time
                all_waypoints.append(Waypoint(
                    waypoint,
                    altitude=max(waypoint.z, 5.0),
                    speed=self.default_speed,
                    pause_duration=2.0,  # hover for inspection
                ))
                inspection_time += 2.0
                current = waypoint

        # Add return to start
        if ordered_points:
            path = self._astar(current, start, environment_size)
            for waypoint in path:
                dist = current.distance_to(waypoint)
                total_distance += dist
                total_time += dist / self.default_speed if self.default_speed > 0 else 0
                all_waypoints.append(Waypoint(
                    waypoint,
                    altitude=max(waypoint.z, 5.0),
                    speed=self.default_speed,
                ))
                current = waypoint

        # Calculate manual inspection time estimate (30% slower)
        manual_time = total_time * 1.43

        return Trajectory(
            waypoints=all_waypoints,
            total_distance=round(total_distance, 2),
            total_time=round(total_time, 2),
            inspection_time=round(inspection_time, 2),
        )

    def _order_inspection_points(
        self,
        start: Point3D,
        points: List[Point3D],
    ) -> List[Point3D]:
        """Order inspection points using nearest-neighbor heuristic."""
        if not points:
            return []
        remaining = list(points)
        ordered = []
        current = start
        while remaining:
            nearest = min(remaining, key=lambda p: current.distance_to(p))
            ordered.append(nearest)
            remaining.remove(nearest)
            current = nearest
        return ordered

    def _astar(
        self,
        start: Point3D,
        goal: Point3D,
        grid_size: Tuple[int, int, int],
    ) -> List[Point3D]:
        """A* pathfinding algorithm."""
        start_grid = self._point_to_grid(start, grid_size)
        goal_grid = self._point_to_grid(goal, grid_size)

        if start_grid is None or goal_grid is None:
            # Fallback: direct line if A* fails
            return self._direct_path(start, goal)

        open_set: List[Tuple[float, int, Point3D]] = [(0, 0, start)]
        came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        g_score: dict[tuple[int, int, int], float] = {start_grid: 0}
        counter = 1
        closed_set: set[tuple[int, int, int]] = set()

        while open_set:
            f, _, current = heapq.heappop(open_set)
            current_grid = self._point_to_grid(current, grid_size)
            if current_grid is None:
                continue

            if current_grid == goal_grid:
                return self._reconstruct_path(came_from, current_grid, start)

            closed_set.add(current_grid)

            for neighbor in self._get_neighbors(current, grid_size):
                neighbor_grid = self._point_to_grid(neighbor, grid_size)
                if neighbor_grid is None or neighbor_grid in closed_set:
                    continue

                move_cost = current.distance_to(neighbor)
                tentative_g = g_score.get(current_grid, float("inf")) + move_cost

                if tentative_g < g_score.get(neighbor_grid, float("inf")):
                    came_from[neighbor_grid] = current_grid
                    g_score[neighbor_grid] = tentative_g
                    h = self._heuristic(neighbor, goal)
                    heapq.heappush(open_set, (tentative_g + h, counter, neighbor))
                    counter += 1

        # Fallback if no path found
        return self._direct_path(start, goal)

    def _point_to_grid(
        self,
        point: Point3D,
        grid_size: Tuple[int, int, int],
    ) -> Optional[tuple[int, int, int]]:
        """Convert a point to grid coordinates."""
        gx = int(point.x / self.grid_resolution)
        gy = int(point.y / self.grid_resolution)
        gz = int(point.z / self.grid_resolution)
        if 0 <= gx < grid_size[0] and 0 <= gy < grid_size[1] and 0 <= gz < grid_size[2]:
            return (gx, gy, gz)
        return None

    def _reconstruct_path(
        self,
        came_from: dict,
        goal_grid: tuple[int, int, int],
        start: Point3D,
    ) -> List[Point3D]:
        """Reconstruct path from A* came_from dict."""
        path = [start]
        current = goal_grid
        while current in came_from:
            current = came_from[current]
            path.append(Point3D(
                x=current[0] * self.grid_resolution,
                y=current[1] * self.grid_resolution,
                z=current[2] * self.grid_resolution,
            ))
        path.reverse()
        return path

    def _direct_path(self, start: Point3D, goal: Point3D) -> List[Point3D]:
        """Generate a direct path as fallback."""
        steps = max(1, int(start.distance_to(goal) / self.grid_resolution))
        path = []
        for i in range(1, steps + 1):
            t = i / steps
            path.append(Point3D(
                x=start.x + (goal.x - start.x) * t,
                y=start.y + (goal.y - start.y) * t,
                z=start.z + (goal.z - start.z) * t,
            ))
        return path
