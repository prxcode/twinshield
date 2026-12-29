import numpy as np
import pytest

from twinshield.anonymizers.pose import FROM_COCO, add_neck, draw_body, draw_pose, usable
from twinshield.anonymizers.redact import Solid
from twinshield.core.config import AnonymizerConfig, SourceConfig, UtilityConfig
from twinshield.core.people import tiles
from twinshield.core.types import Clip, PersonBox
from twinshield.sources.saved import ClipWriter, SavedSource
from twinshield.utility.coverage import Coverage

BOXES = [PersonBox((10, 10, 30, 60), 0, person_id=5), PersonBox((60, 20, 80, 70), 1, person_id=6)]


def make_clip(frame=0, camera="a"):
    images = np.random.default_rng(frame).integers(100, 110, (1, 80, 100, 3), dtype=np.uint8)
    for box, shade in zip(BOXES, (250, 5), strict=True):
        x1, y1, x2, y2 = box.xyxy
        images[0, y1:y2, x1:x2] = shade
    return Clip(camera, [frame], [frame / 2], images, [BOXES])


class FakeFinder:
    """Only finds the first person."""

    def find(self, image):
        return np.array([BOXES[0].xyxy], dtype=float)


def fake_pose(image, box):
    x = np.linspace(box[0], box[2], 18)
    return np.column_stack([x, np.linspace(box[1], box[3], 18), np.ones(18)])


def test_tiles_cover_the_image():
    seen = np.zeros((1080, 1920), dtype=bool)
    for x1, y1, x2, y2 in tiles(1080, 1920)[1:]:
        seen[y1:y2, x1:x2] = True
    assert seen.all()


def test_coverage_counts_people_the_detector_missed(tmp_path):
    method = Solid(AnonymizerConfig(name="solid"), 0)
    for finder, missed in ((None, 0.0), (FakeFinder(), 0.5)):
        method.finder = finder
        root = tmp_path / str(missed)
        writer = ClipWriter(root)
        writer.add(method.anonymize(make_clip()))
        writer.close()
        anon = SavedSource(SourceConfig(name="saved", root=root, split="all"))
        found = {
            m.name: m.value
            for m in Coverage(UtilityConfig(name="coverage"), 0).evaluate(anon, anon)
        }
        assert found == {"coverage.partly_visible": missed, "coverage.fully_visible": missed}


def test_neck_is_between_the_shoulders():
    coco = np.column_stack([np.arange(17.0), np.arange(17.0), np.ones(17)])
    joints = add_neck(coco)
    assert len(joints) == len(FROM_COCO) + 1 == 18
    assert joints[1].tolist() == [5.5, 5.5, 1]


def test_unsure_joints_are_not_drawn():
    joints = fake_pose(None, (50, 50, 150, 450))
    assert usable(joints)
    assert draw_pose(joints, (256, 512)).getbbox() and draw_body(joints, (256, 512), 400).getbbox()
    joints[:, 2] = 0.1
    assert not usable(joints)
    assert draw_pose(joints, (256, 512)).getbbox() is None
    assert draw_body(joints, (256, 512), 400).getbbox() is None


@pytest.fixture
def synthetic(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from PIL import Image

    from twinshield.anonymizers import synthetic as module

    class FakePose:
        find = staticmethod(fake_pose)

    monkeypatch.setattr(module, "PoseFinder", FakePose)

    def make(scope="track"):
        method = module.Synthetic(AnonymizerConfig(name="synthetic", scope=scope), 0)
        method.seen = []

        def generate(crops, bodies, poses, names):
            method.seen += crops
            return [Image.new("RGB", (256, 512), (0, 200, 0)) for _ in names]

        method.generate = generate
        return method

    return make


def test_missing_package_is_reported_at_the_start(synthetic, monkeypatch):
    from twinshield.anonymizers import synthetic as module

    monkeypatch.setattr(module, "find_spec", lambda name: None if name == "peft" else name)
    with pytest.raises(ValueError, match="needs peft, run: pip install"):
        synthetic()


def test_generator_never_sees_real_people(synthetic):
    method = synthetic()
    clip = make_clip()
    before = clip.images.copy()
    # frames where the people are gone, so the background is known
    empty = np.full((80, 100, 3), 105, dtype=np.uint8)
    method.background = {"a": empty}
    out = method.anonymize(clip)
    assert np.array_equal(clip.images, before)
    assert len(method.seen) == 2
    inside = np.zeros((80, 100), dtype=bool)
    for x1, y1, x2, y2 in out.meta["hidden"][0]:
        inside[y1:y2, x1:x2] = True
    assert np.array_equal(out.images[0][~inside], before[0][~inside])
    # neither the white nor the black person is left in the frame or in the generator input
    for pixels in (out.images[0][inside][:, [0, 2]], *(np.asarray(c) for c in method.seen)):
        assert pixels.max() < 240
    assert np.abs(out.images[0][inside].astype(int) - 5).max(axis=-1).min() > 50


def test_light_is_matched_without_looking_at_people(synthetic):
    from twinshield.anonymizers.synthetic import match_light

    plate = np.full((400, 400, 3), 100, dtype=np.uint8)
    frame = np.full((400, 400, 3), 130, dtype=np.uint8)
    frame[100:200, 100:200] = 0
    out = match_light(plate, frame, [(100, 100, 200, 200)])
    assert np.abs(out.astype(int) - 130).max() <= 2


def test_background_ignores_people(synthetic):
    from twinshield.anonymizers.synthetic import empty_background

    images = [np.full((80, 100, 3), 105, dtype=np.uint8) for _ in range(3)]
    for image in images[:2]:
        image[10:20, 10:20] = 250
    areas = [(10, 10, 20, 20)]
    assert (empty_background(images, [areas, areas, []]) == 105).all()
    # nobody ever leaves this place, so it is filled from the pixels next to it
    images[2][10:20, 10:20] = 250
    assert (empty_background(images, [areas] * 3) == 105).all()


@pytest.mark.parametrize(
    "scope, same_frame, same_camera", [("frame", 0, 0), ("track", 2, 0), ("session", 2, 2)]
)
def test_scope_decides_how_long_a_new_look_is_kept(synthetic, scope, same_frame, same_camera):
    method = synthetic(scope)
    found = np.array([b.xyxy for b in BOXES], dtype=float)
    first = method.identities("a", 0, found, BOXES)
    assert len(set(first)) == 2
    assert len(set(first) & set(method.identities("a", 1, found, BOXES))) == same_frame
    assert len(set(first) & set(method.identities("b", 0, found, BOXES))) == same_camera
