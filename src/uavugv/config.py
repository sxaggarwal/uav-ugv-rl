"""Environment configuration and difficulty presets."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

ObsMode = Literal["basic", "rich"]
TeamMode = Literal["none", "blind", "aware"]


@dataclass(frozen=True)
class RewardConfig:
    new_cell: float = 0.1  # per newly explored (team-new) free cell
    step: float = -0.01  # time cost every step
    collision: float = -0.5  # moving into obstacle / boundary
    redundant: float = -0.05  # step that reveals nothing new
    goal: float = 5.0  # reaching the coverage goal


@dataclass(frozen=True)
class EnvConfig:
    size: int = 20
    obstacle_density: float = 0.15
    uav_sensor: int = 2  # square sensing radius
    ugv_sensor: int = 1
    coverage_goal: float = 0.95
    max_steps: int | None = None  # default derived from size / sensor
    obs_mode: ObsMode = "basic"
    team: TeamMode = "none"
    reward: RewardConfig = field(default_factory=RewardConfig)

    @property
    def episode_limit(self) -> int:
        if self.max_steps is not None:
            return self.max_steps
        return int(2.5 * self.size**2 / (2 * self.uav_sensor + 1))

    def with_(self, **kw) -> "EnvConfig":
        return replace(self, **kw)


DIFFICULTY: dict[str, dict] = {
    "easy": dict(size=15, obstacle_density=0.10, uav_sensor=3),
    "medium": dict(size=20, obstacle_density=0.15, uav_sensor=2),
    "hard": dict(size=25, obstacle_density=0.25, uav_sensor=1),
}


def make_config(difficulty: str = "medium", **overrides) -> EnvConfig:
    return EnvConfig(**{**DIFFICULTY[difficulty], **overrides})
