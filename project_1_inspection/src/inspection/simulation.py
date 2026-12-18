"""Simulation environment for UAV inspection missions."""

from __future__ import annotations

import random
from typing import List, Optional

import numpy as np

from .flight_planner import Point3D, Obstacle
from .cv_pipeline import CVPipeline, DetectionResults
from .inspector import Inspector


class InspectionSimulation:
    """
    Simulates a complete inspection environment for testing.

    Generates mock 3D environments with obstacles, inspection targets,
    and simulated camera frames.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def create_bridge_environment(
        self,
        length: float = 100.0,
        width: float = 10.0,
        height: float = 20.0,
        num_obstacles: int = 3,
    ) -> dict:
        """
        Create a simulated bridge inspection environment.

        Returns dict with environment config, inspection points, and obstacles.
        """
        inspection_points = []
        # Points along the bridge
        for i in range(int(length / 10)):
            inspection_points.append(Point3D(
                x=i * 10 + 5,
                y=width / 2,
                z=height + 5,  # 5m above bridge deck
            ))
            # Side inspection points
            inspection_points.append(Point3D(
                x=i * 10 + 5,
                y=1,
                z=height,
            ))
            inspection_points.append(Point3D(
                x=i * 10 + 5,
                y=width - 1,
                z=height,
            ))

        obstacles = []
        for _ in range(num_obstacles):
            obstacles.append(Obstacle(
                center=Point3D(
                    x=random.uniform(10, length - 10),
                    y=random.uniform(1, width - 1),
                    z=random.uniform(5, height - 5),
                ),
                radius=random.uniform(2, 5),
                height=random.uniform(3, 10),
            ))

        environment_size = (int(length), int(width), int(height + 20))

        return {
            "environment_type": "bridge",
            "environment_size": environment_size,
            "inspection_points": inspection_points,
            "obstacles": obstacles,
            "start_point": Point3D(5, width / 2, height + 10),
        }

    def create_power_line_environment(
        self,
        num_towers: int = 5,
        span_length: float = 50.0,
        tower_height: float = 30.0,
    ) -> dict:
        """Create a simulated power line inspection environment."""
        inspection_points = []
        for i in range(num_towers):
            x = i * span_length
            # Tower inspection points
            inspection_points.append(Point3D(x=x, y=0, z=tower_height))
            inspection_points.append(Point3D(x=x, y=0, z=tower_height * 0.5))
            # Cable inspection points
            for j in range(1, 4):
                inspection_points.append(Point3D(
                    x=x + span_length * j / 4,
                    y=0,
                    z=tower_height - 5 * j,
                ))

        environment_size = (int(num_towers * span_length), 10, tower_height + 20)

        return {
            "environment_type": "power_line",
            "environment_size": environment_size,
            "inspection_points": inspection_points,
            "obstacles": [],
            "start_point": Point3D(0, 0, tower_height + 10),
        }

    def generate_camera_frames(
        self,
        num_frames: int = 10,
        frame_size: tuple = (224, 224),
    ) -> List[np.ndarray]:
        """Generate simulated camera frames."""
        frames = []
        for _ in range(num_frames):
            # Simulate different lighting conditions
            base_brightness = random.uniform(50, 255)
            frame = np.full((*frame_size, 3), base_brightness, dtype=np.uint8)
            # Add some noise
            noise = np.random.normal(0, 10, (*frame_size, 3)).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            frames.append(frame)
        return frames

    def run_full_simulation(
        self,
        env_config: dict,
        defects_per_point: int = 2,
        cv_seed: Optional[int] = None,
    ) -> dict:
        """
        Run a complete inspection simulation.

        Args:
            env_config: Environment config from create_*_environment()
            defects_per_point: Number of defects to simulate per point
            cv_seed: Random seed for CV pipeline

        Returns:
            Simulation results dict
        """
        inspector = Inspector(
            mission_id=f"sim_{env_config['environment_type']}",
            cv_pipeline=CVPipeline(seed=cv_seed),
        )

        # Add obstacles to flight planner
        for obstacle in env_config.get("obstacles", []):
            inspector.flight_planner.add_obstacle(obstacle)

        # Run inspection
        report = inspector.inspect_site(
            inspection_points=env_config["inspection_points"],
            start_point=env_config["start_point"],
            environment_size=env_config["environment_size"],
            simulate_cv=True,
            defects_per_point=defects_per_point,
        )

        return {
            "report": report.to_dict(),
            "environment": {
                "type": env_config["environment_type"],
                "size": env_config["environment_size"],
                "num_inspection_points": len(env_config["inspection_points"]),
            },
        }
