from __future__ import annotations

import json
from collections.abc import Iterator

from twinshield.core.config import SourceConfig
from twinshield.core.interfaces import VideoSource
from twinshield.core.registry import register
from twinshield.core.types import Clip, PersonBox
from twinshield.sources.common import FrameRecord, make_clips, pick_cameras, split_frames

# frame numbers count at 10 fps, labels are on every fifth frame
FPS = 10.0


@register("source", "wildtrack")
class WildtrackSource(VideoSource):
    """Reads the Image_subsets and annotations_positions folders of WILDTRACK."""

    def __init__(self, cfg: SourceConfig) -> None:
        super().__init__(cfg)
        files = sorted((cfg.root / "annotations_positions").glob("*.json"))
        if not files:
            raise FileNotFoundError(f"no annotations_positions/*.json in {cfg.root}")
        folders = sorted(p.name for p in (cfg.root / "Image_subsets").iterdir() if p.is_dir())
        self._cameras = pick_cameras(cfg.cameras, folders)
        self.frames = [
            (int(f.stem), int(f.stem) / FPS, f.stem, json.loads(f.read_text(encoding="utf-8")))
            for f in files
        ]

    @property
    def cameras(self) -> list[str]:
        return self._cameras

    def clips(self, camera_id: str) -> Iterator[Clip]:
        # folders are C1 to C7, viewNum in the labels starts at 0
        view_num = int(camera_id[1:]) - 1
        tracks: dict[int, int] = {}
        records = []
        for frame_id, timestamp, stem, people in split_frames(self.frames, self.cfg.split):
            boxes = []
            for person in people:
                for view in person["views"]:
                    # people outside this view have -1 for all corners
                    if view["viewNum"] != view_num or view["xmax"] < 0:
                        continue
                    pid = person["personID"]
                    boxes.append(
                        PersonBox(
                            xyxy=(view["xmin"], view["ymin"], view["xmax"], view["ymax"]),
                            track_id=tracks.setdefault(pid, len(tracks)),
                            person_id=pid,
                        )
                    )
            path = self.cfg.root / "Image_subsets" / camera_id / f"{stem}.png"
            records.append(FrameRecord(frame_id, timestamp, path, boxes))
        return make_clips(camera_id, records, self.cfg)
