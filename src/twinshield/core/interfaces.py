from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence

import numpy as np

from twinshield.core.config import (
    AnonymizerConfig,
    ProbeConfig,
    SourceConfig,
    UtilityConfig,
)
from twinshield.core.types import AuditEvent, Clip, Metric


class VideoSource(ABC):
    """Real footage, saved anonymized output and simulator renders all use this."""

    def __init__(self, cfg: SourceConfig) -> None:
        self.cfg = cfg

    @property
    @abstractmethod
    def cameras(self) -> Sequence[str]: ...

    @abstractmethod
    def clips(self, camera_id: str) -> Iterator[Clip]:
        """Yield clips in time order. Must give the same clips every time it is called."""

    def to_ground(self, camera_id: str, point: np.ndarray) -> np.ndarray | None:
        """Turn an image point on the floor into metres. None if the cameras are not calibrated."""
        return None


class Anonymizer(ABC):
    def __init__(self, cfg: AnonymizerConfig, seed: int) -> None:
        self.cfg = cfg
        self.seed = seed

    @abstractmethod
    def anonymize(self, clip: Clip) -> Clip:
        """Return a new clip with the same shape and frame ids. Never edit the input."""

    def prepare(self, source: VideoSource) -> None:  # noqa: B027
        """Look at a whole video before it is anonymized, for example to find the background."""

    def close(self) -> None:  # noqa: B027
        """Free models. Called when all video is done."""

    def reset(self) -> None:  # noqa: B027
        """Clear identity memory. Called between cameras unless scope is session."""


class LeakageProbe(ABC):
    # sums per true person, saved next to the results so that two runs can be compared
    per_person: dict[str, list[float]] | None = None

    def __init__(self, cfg: ProbeConfig, seed: int) -> None:
        self.cfg = cfg
        self.seed = seed

    def fit(self, raw: VideoSource, anon: VideoSource) -> None:
        """Train on the train split. A frozen attacker leaves this as is."""
        if self.cfg.attacker != "frozen":
            raise NotImplementedError(f"{type(self).__name__} has no {self.cfg.attacker} attack")

    @abstractmethod
    def evaluate(self, raw: VideoSource, anon: VideoSource) -> list[Metric]: ...


class UtilityEvaluator(ABC):
    def __init__(self, cfg: UtilityConfig, seed: int) -> None:
        self.cfg = cfg
        self.seed = seed

    @abstractmethod
    def evaluate(self, raw: VideoSource, anon: VideoSource) -> list[Metric]: ...


class AuditLogger(ABC):
    """Append only log. Do not put person ids or image data in event details."""

    @abstractmethod
    def log(self, event: AuditEvent) -> None: ...

    @abstractmethod
    def verify(self) -> bool:
        """Return False if any stored event was changed, removed or reordered."""
