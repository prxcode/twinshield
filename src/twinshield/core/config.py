from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ComponentConfig(StrictModel):
    """Picks a registered component by name. The component validates its own params."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class SourceConfig(ComponentConfig):
    root: Path
    cameras: tuple[str, ...] = ()
    split: Literal["train", "val", "test", "all"] = "test"
    clip_len: int = Field(default=1, ge=1)
    clip_overlap: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check_overlap(self) -> SourceConfig:
        if self.clip_overlap >= self.clip_len:
            raise ValueError("clip_overlap must be smaller than clip_len")
        return self


class AnonymizerConfig(ComponentConfig):
    # how long one fake identity is kept: a frame, a track in one camera, or all cameras
    scope: Literal["frame", "track", "session"] = "track"


class ProbeConfig(ComponentConfig):
    # frozen: off the shelf, adaptive: trained on our output, white_box: also has our weights
    attacker: Literal["frozen", "adaptive", "white_box"] = "frozen"


class UtilityConfig(ComponentConfig):
    pass


class RunConfig(StrictModel):
    name: str
    seed: int = 0
    out_dir: Path = Path("runs")
    max_vram_gb: float = Field(default=7.5, gt=0)
    source: SourceConfig
    anonymizer: AnonymizerConfig
    probes: tuple[ProbeConfig, ...] = ()
    utility: tuple[UtilityConfig, ...] = ()

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def fingerprint(self) -> str:
        # paths differ between machines so they are left out
        data = self.model_dump(mode="json", exclude={"out_dir": True, "source": {"root"}})
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]
