from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator


@dataclass(frozen=True, slots=True)
class PersonBox:
    xyxy: tuple[float, float, float, float]
    track_id: int
    # person_id is ground truth shared across cameras, None when unknown
    person_id: int | None = None
    score: float = 1.0


@dataclass(slots=True)
class Clip:
    """Consecutive frames from one camera. images is (T, H, W, 3) uint8 RGB."""

    camera_id: str
    frame_ids: list[int]
    timestamps: list[float]
    images: np.ndarray
    boxes: list[list[PersonBox]]
    masks: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.images.ndim != 4 or self.images.shape[-1] != 3:
            raise ValueError(f"images must be (T, H, W, 3), got {self.images.shape}")
        if self.images.dtype != np.uint8:
            raise ValueError(f"images must be uint8, got {self.images.dtype}")
        t = len(self.images)
        if not len(self.frame_ids) == len(self.timestamps) == len(self.boxes) == t:
            raise ValueError("frame_ids, timestamps and boxes must match the number of frames")
        if self.masks is not None and self.masks.shape != self.images.shape[:3]:
            raise ValueError(f"masks must be (T, H, W), got {self.masks.shape}")

    def __len__(self) -> int:
        return len(self.images)


class Metric(BaseModel):
    """One reported number. A value can only exist if the run really finished."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    status: Literal["ok", "not_run", "failed"] = "not_run"
    value: FiniteFloat | None = None
    ci_low: FiniteFloat | None = None
    ci_high: FiniteFloat | None = None
    n: int | None = Field(default=None, ge=1)
    higher_is_better: bool
    note: str = ""

    @model_validator(mode="after")
    def check_value(self) -> Metric:
        if self.status == "ok" and (self.value is None or self.n is None):
            raise ValueError("status ok needs both value and n")
        if self.status != "ok" and any(
            v is not None for v in (self.value, self.ci_low, self.ci_high)
        ):
            raise ValueError(f"status {self.status} cannot carry numbers")
        if (self.ci_low is None) != (self.ci_high is None):
            raise ValueError("give both ci bounds or none")
        if self.ci_low is not None and self.ci_low > self.ci_high:
            raise ValueError("ci_low is above ci_high")
        return self


class AuditEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    kind: Literal["run_start", "raw_read", "anonymize", "evaluate", "export", "delete", "run_end"]
    camera_id: str | None = None
    frame_ids: tuple[int, ...] = ()
    details: dict[str, Any] = Field(default_factory=dict)
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))
