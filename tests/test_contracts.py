import numpy as np
import pytest
from pydantic import ValidationError

from twinshield.core.config import (
    AnonymizerConfig,
    ProbeConfig,
    RunConfig,
    SourceConfig,
)
from twinshield.core.interfaces import Anonymizer, LeakageProbe, VideoSource
from twinshield.core.types import Clip, Metric, PersonBox


def make_clip(camera_id="c1", t=4):
    rng = np.random.default_rng(0)
    return Clip(
        camera_id=camera_id,
        frame_ids=list(range(t)),
        timestamps=[i / 2 for i in range(t)],
        images=rng.integers(1, 256, (t, 32, 48, 3), dtype=np.uint8),
        boxes=[[PersonBox((8, 4, 20, 28), track_id=1, person_id=7)] for _ in range(t)],
    )


class FakeSource(VideoSource):
    cameras = ("c1", "c2")

    def clips(self, camera_id):
        yield make_clip(camera_id)


class SolidFill(Anonymizer):
    def anonymize(self, clip):
        images = clip.images.copy()
        for image, boxes in zip(images, clip.boxes, strict=True):
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy)
                image[y1:y2, x1:x2] = 0
        return Clip(clip.camera_id, clip.frame_ids, clip.timestamps, images, clip.boxes)


class PixelMatch(LeakageProbe):
    def evaluate(self, raw, anon):
        same = [
            float((a.images == b.images).mean())
            for cam in raw.cameras
            for a, b in zip(raw.clips(cam), anon.clips(cam), strict=True)
        ]
        return [
            Metric(
                name="pixel_match",
                status="ok",
                value=float(np.mean(same)),
                n=len(same),
                higher_is_better=False,
            )
        ]


def make_source():
    return FakeSource(SourceConfig(name="fake", root="data"))


def test_anonymizer_edits_only_the_person():
    clip = make_clip()
    before = clip.images.copy()
    out = SolidFill(AnonymizerConfig(name="solid"), seed=0).anonymize(clip)
    assert np.array_equal(clip.images, before)
    assert out.images.shape == clip.images.shape
    assert (out.images[:, 4:28, 8:20] == 0).all()
    assert np.array_equal(out.images[:, :, 20:], before[:, :, 20:])


def test_probe_runs_on_two_sources():
    probe = PixelMatch(ProbeConfig(name="pixel"), seed=0)
    probe.fit(make_source(), make_source())
    assert probe.evaluate(make_source(), make_source())[0].value == 1.0


def test_adaptive_probe_must_implement_fit():
    probe = PixelMatch(ProbeConfig(name="pixel", attacker="adaptive"), seed=0)
    with pytest.raises(NotImplementedError):
        probe.fit(make_source(), make_source())


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "not_run", "value": 0.5},
        {"status": "failed", "ci_low": 0.1, "ci_high": 0.2},
        {"status": "ok"},
        {"status": "ok", "value": float("nan"), "n": 3},
        {"status": "ok", "value": 0.5, "n": 3, "ci_low": 0.9, "ci_high": 0.1},
    ],
)
def test_metric_rejects_bad_numbers(fields):
    with pytest.raises(ValidationError):
        Metric(name="map", higher_is_better=False, **fields)


def test_clip_rejects_wrong_shape():
    clip = make_clip()
    with pytest.raises(ValueError):
        Clip("c1", clip.frame_ids[:-1], clip.timestamps, clip.images, clip.boxes)


def test_run_config_from_yaml(tmp_path):
    path = tmp_path / "run.yaml"
    text = "name: demo\nsource: {name: fake, root: data}\nanonymizer: {name: solid}\n"
    path.write_text(text, encoding="utf-8")
    cfg = RunConfig.from_yaml(path)
    path.write_text(text.replace("root: data", "root: other"), encoding="utf-8")
    assert RunConfig.from_yaml(path).fingerprint() == cfg.fingerprint()
    path.write_text(text + "seed: 1\n", encoding="utf-8")
    assert RunConfig.from_yaml(path).fingerprint() != cfg.fingerprint()
    path.write_text(text + "sede: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        RunConfig.from_yaml(path)
