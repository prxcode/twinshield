from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from twinshield.core.config import SourceConfig
from twinshield.core.interfaces import VideoSource
from twinshield.core.types import Clip, PersonBox
from twinshield.sources.common import FrameRecord, make_clips, pick_cameras

# frame numbers count at 10 fps, labels are on every fifth frame
FPS = 10.0
# frame numbers where the val and test parts start: 60% and 70% of the recording
VAL_START, TEST_START = 1200, 1400
# calibration files use these names for C1 to C7
CAMERAS = ("CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3")


def load_ground(folder: Path, camera_id: str) -> np.ndarray | None:
    """Matrix from image pixels to metres on the floor."""
    inner = sorted((folder / "intrinsic_zero").glob("*.xml"))
    outer = sorted((folder / "extrinsic").glob("*.xml"))
    names = [camera_name(p) for p in outer]
    name = CAMERAS[int(camera_id[1:]) - 1]
    if name not in names:
        return None
    root = ElementTree.parse(next(p for p in inner if camera_name(p) == name)).getroot()
    camera = np.array(root.find("camera_matrix/data").text.split(), dtype=float).reshape(3, 3)
    root = ElementTree.parse(outer[names.index(name)]).getroot()
    rvec, tvec = (np.array(root.find(k).text.split(), dtype=float) for k in ("rvec", "tvec"))
    angle = np.linalg.norm(rvec)
    x, y, z = rvec / angle
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    turn = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
    # the floor is z = 0 and the files use centimetres
    to_image = camera @ np.column_stack([turn[:, 0], turn[:, 1], tvec])
    return np.diag([0.01, 0.01, 1.0]) @ np.linalg.inv(to_image)


def camera_name(path: Path) -> str:
    return path.stem.split("_", 1)[1]


def part_of(frame_id: int) -> str:
    if frame_id < VAL_START:
        return "train"
    return "val" if frame_id < TEST_START else "test"


class WildtrackSource(VideoSource):
    """Reads the Image_subsets and annotations_positions folders of WILDTRACK."""

    def __init__(self, cfg: SourceConfig) -> None:
        super().__init__(cfg)
        files = sorted((cfg.root / "annotations_positions").glob("*.json"))
        if not files:
            raise FileNotFoundError(f"no annotations_positions/*.json in {cfg.root}")
        folders = sorted(p.name for p in (cfg.root / "Image_subsets").iterdir() if p.is_dir())
        self._cameras = pick_cameras(cfg.cameras, folders)
        self.ground: dict[str, np.ndarray | None] = {}
        self.frames = [
            (int(f.stem), int(f.stem) / FPS, f.stem, json.loads(f.read_text(encoding="utf-8")))
            for f in files
        ]

    def to_ground(self, camera_id: str, point: np.ndarray) -> np.ndarray | None:
        if camera_id not in self.ground:
            self.ground[camera_id] = load_ground(self.cfg.root / "calibrations", camera_id)
        matrix = self.ground[camera_id]
        if matrix is None:
            return None
        x, y, w = matrix @ (*point, 1.0)
        return np.array([x / w, y / w])

    @property
    def cameras(self) -> list[str]:
        return self._cameras

    def clips(self, camera_id: str) -> Iterator[Clip]:
        # folders are C1 to C7, viewNum in the labels starts at 0
        view_num = int(camera_id[1:]) - 1
        tracks: dict[int, int] = {}
        records = []
        for frame_id, timestamp, stem, people in self.frames:
            # uses the frame number, so a partly downloaded dataset is split the same way
            if self.cfg.split not in ("all", part_of(frame_id)):
                continue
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
