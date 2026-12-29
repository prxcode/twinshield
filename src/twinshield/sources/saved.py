from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from PIL import Image

from twinshield.core.config import SourceConfig
from twinshield.core.interfaces import VideoSource
from twinshield.core.types import Clip, PersonBox
from twinshield.sources.common import FrameRecord, make_clips, pick_cameras, split_frames


class ClipWriter:
    """Writes clips as PNG. True person ids go to labels.json, which must not be shared."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.index: dict[str, dict[int, dict]] = {}
        self.people: dict[str, dict[int, int]] = {}
        root.mkdir(parents=True)

    def add(self, clip: Clip) -> None:
        frames = self.index.setdefault(clip.camera_id, {})
        people = self.people.setdefault(clip.camera_id, {})
        (self.root / clip.camera_id).mkdir(exist_ok=True)
        for i, frame_id in enumerate(clip.frame_ids):
            # overlapping clips repeat frames, keep the first one
            if frame_id in frames:
                continue
            path = self.root / clip.camera_id / f"{frame_id:08d}.png"
            Image.fromarray(clip.images[i]).save(path, compress_level=1)
            frames[frame_id] = {
                "frame_id": frame_id,
                "timestamp": clip.timestamps[i],
                "boxes": [
                    {"xyxy": b.xyxy, "track_id": b.track_id, "score": b.score}
                    for b in clip.boxes[i]
                ],
            }
            if "hidden" in clip.meta:
                frames[frame_id]["hidden"] = clip.meta["hidden"][i]
            for b in clip.boxes[i]:
                if b.person_id is not None:
                    people[b.track_id] = b.person_id

    def close(self) -> None:
        index = {camera: list(frames.values()) for camera, frames in self.index.items()}
        (self.root / "index.json").write_text(json.dumps(index), encoding="utf-8")
        (self.root / "labels.json").write_text(json.dumps(self.people), encoding="utf-8")


class SavedSource(VideoSource):
    def __init__(self, cfg: SourceConfig) -> None:
        super().__init__(cfg)
        self.index = json.loads((cfg.root / "index.json").read_text(encoding="utf-8"))
        labels = cfg.root / "labels.json"
        self.people = json.loads(labels.read_text(encoding="utf-8")) if labels.exists() else {}
        self._cameras = pick_cameras(cfg.cameras, list(self.index))

    @property
    def cameras(self) -> list[str]:
        return self._cameras

    def clips(self, camera_id: str) -> Iterator[Clip]:
        people = self.people.get(camera_id, {})
        records = [
            FrameRecord(
                frame_id=frame["frame_id"],
                timestamp=frame["timestamp"],
                path=self.cfg.root / camera_id / f"{frame['frame_id']:08d}.png",
                boxes=[
                    PersonBox(
                        xyxy=tuple(b["xyxy"]),
                        track_id=b["track_id"],
                        person_id=people.get(str(b["track_id"])),
                        score=b["score"],
                    )
                    for b in frame["boxes"]
                ],
                hidden=frame.get("hidden"),
            )
            for frame in split_frames(self.index[camera_id], self.cfg.split)
        ]
        return make_clips(camera_id, records, self.cfg)
