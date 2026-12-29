import io
import json
import urllib.error

import numpy as np
import pytest

pytest.importorskip("scipy")

from twinshield.core.config import ProbeConfig, SourceConfig
from twinshield.core.idf1 import idf1
from twinshield.core.types import Clip, PersonBox
from twinshield.probes import vlm
from twinshield.probes.reid import Crops, rank
from twinshield.probes.trajectory import Track, Trajectory, join, pair_scores, quality
from twinshield.sources.wildtrack import WildtrackSource, load_ground, part_of
from twinshield.utility.tracking import link


def make_track(camera, person, x, look, times=(0, 1)):
    look = np.array(look, dtype=float)
    places = {t: np.array([x, 0.0]) for t in times}
    return Track(camera, person, len(times), places, look=look / np.linalg.norm(look))


def test_idf1():
    assert idf1(np.array([[4, 0], [0, 6]]), 10, 10) == 1.0
    # one person cut into two tracks, only the longer one counts
    assert idf1(np.array([[6], [4]]), 10, 10) == 0.6
    # extra boxes that belong to nobody lower the score
    assert idf1(np.array([[5]]), 15, 5) == 0.5


def test_motion_joins_people_standing_in_the_same_place():
    # everybody looks the same, so only the position helps
    tracks = [make_track(c, p, 5.0 * p + 0.1 * (c == "b"), [1, 1]) for c in "ab" for p in (0, 1)]
    look, distance = pair_scores(tracks)
    group = join(tracks, -np.where(np.isnan(distance), 100, distance), -1.0)
    assert quality(tracks, group) == 1.0
    assert quality(tracks, np.arange(4)) == 0.5


def test_join_never_puts_two_tracks_of_one_camera_together():
    tracks = [make_track("a", 0, 0, [1, 0]), make_track("a", 1, 0, [1, 0])]
    assert len(set(join(tracks, np.ones((2, 2)), 0.0))) == 2


def test_trajectory_picks_look_when_position_is_useless():
    tracks = [
        make_track(c, p, 0.0, np.eye(3)[p], times=(i,))
        for i, c in enumerate("ab")
        for p in range(3)
    ]
    probe = object.__new__(Trajectory)
    look, distance = pair_scores(tracks)
    assert np.isnan(distance).all()
    rule = probe.pick_rule(tracks, "both")
    group = join(tracks, probe.score(look, distance, rule.weight), rule.limit)
    assert quality(tracks, group) == 1.0


def test_swapped_people_fall_to_chance():
    rng = np.random.default_rng(0)
    # people have 1 to 5 crops per camera, and crops of one person look alike
    people = np.tile(np.repeat(np.arange(60), np.arange(60) % 5 + 1), 2)
    cameras = np.repeat(["a", "b"], len(people) // 2)
    features = np.eye(60)[people] + rng.normal(0, 0.01, (len(people), 60))
    gallery = Crops(features, people, cameras)
    assert rank(gallery, gallery, 0).ap.mean() > 0.99
    found = []
    for _ in range(100):
        swapped = rng.permutation(60)[people]
        result = rank(Crops(features, swapped, cameras), gallery, 0)
        found.append((result.ap - result.chance).mean())
    assert np.mean(found) == pytest.approx(0, abs=3 * np.std(found) / 10)


def test_chance_matches_the_formula_without_any_structure():
    rng = np.random.default_rng(0)
    crops = Crops(rng.normal(size=(400, 8)), np.tile(np.arange(20), 20), np.repeat(["a", "b"], 200))
    # expected average precision of a random order with 10 matches in 200 crops
    harmonic = np.sum(1 / np.arange(1, 201))
    expected = (harmonic + 9 / 199 * (200 - harmonic)) / 200
    assert rank(crops, crops, 0).chance.mean() == pytest.approx(expected, abs=0.004)


def test_link_follows_a_walking_person_through_a_gap():
    box = np.array([[0.0, 0.0, 20.0, 50.0]])
    other = np.array([[400.0, 0.0, 420.0, 50.0]])
    step = np.array([15.0, 0, 15, 0])
    frames = [np.vstack([box + step * t, other]) for t in range(5)]
    frames[2] = other
    ids = link(frames, max_move=0.7, max_missed=2)
    assert ids[0][0] == ids[1][0] == ids[3][0] == ids[4][0]
    assert ids[0][1] == ids[2][0] == ids[4][1]


def test_link_starts_a_new_track_after_a_jump():
    boxes = [np.array([[0.0, 0, 20, 50]]), np.array([[300.0, 0, 320, 50]])]
    assert [i[0] for i in link(boxes, 0.7, 2)] == [0, 1]
    assert link([np.zeros((0, 4)), boxes[0]], 0.7, 2)[1].tolist() == [0]


def test_wildtrack_parts():
    assert [part_of(i) for i in (0, 1195, 1200, 1395, 1400)] == [
        "train", "train", "val", "val", "test",
    ]  # fmt: skip


def test_ground_position(tmp_path):
    # camera 10 m above the floor, looking straight down
    files = {
        "intrinsic_zero/intr_CVLab1.xml": (
            "<camera_matrix><data>1000 0 500 0 1000 500 0 0 1</data></camera_matrix>"
        ),
        "extrinsic/extr_CVLab1.xml": "<rvec>3.141592653589793 0 0</rvec><tvec>0 0 1000</tvec>",
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"<opencv_storage>{text}</opencv_storage>")
    matrix = load_ground(tmp_path, "C1")
    x, y, w = matrix @ (600, 500, 1)
    assert (x / w, y / w) == pytest.approx((1.0, 0.0))
    assert load_ground(tmp_path, "C2") is None


def test_kappa():
    a = np.array(["red", "blue"] * 10)
    assert vlm.kappa(a, a) == 1.0
    assert vlm.kappa(a, np.array(["red"] * 20)) == 0.0


class OneCropSource(WildtrackSource):
    """Three people with their own shirt color, seen by two cameras."""

    def __init__(self):
        self.cfg = SourceConfig(name="x", root=".")

    cameras = ("a", "b")

    def clips(self, camera_id):
        image = np.zeros((40, 60, 3), dtype=np.uint8)
        for i in range(3):
            image[:, 20 * i : 20 * i + 20] = 10 * i + 10
        boxes = [PersonBox((20 * i, 0, 20 * i + 20, 40), i, person_id=i) for i in range(3)]
        yield Clip(camera_id, [0], [0.0], image[None], [boxes])


@pytest.fixture
def fake_vlm(monkeypatch, tmp_path):
    monkeypatch.setenv("TWINSHIELD_WEIGHTS", str(tmp_path))

    def call(self, path, data=None):
        if path == "/api/tags":
            return {"models": [{"name": "fake", "digest": "0" * 64}]}
        if path == "/api/generate":
            return {}
        import base64
        import io

        from PIL import Image

        image = Image.open(io.BytesIO(base64.b64decode(data["messages"][0]["images"][0])))
        shade = int(np.asarray(image).mean())
        if shade == 0:
            return {"message": {"content": "not json"}}
        answer = {k: "unclear" for k in vlm.QUESTIONS}
        answer["upper_color"] = vlm.COLORS[shade // 10]
        return {"message": {"content": json.dumps(answer)}}

    monkeypatch.setattr(vlm.VlmProbe, "call", call)
    return vlm.VlmProbe(ProbeConfig(name="vlm", params={"model": "fake"}), seed=0)


def test_vlm_links_people_by_answers(fake_vlm):
    found = {m.name: m for m in fake_vlm.evaluate(OneCropSource(), OneCropSource())}
    assert found["vlm.map_anon"].value == 1.0
    assert found["vlm.kappa_upper_color"].value == 1.0
    assert "vlm.kappa_hat" not in found
    assert found["vlm.reply_rate"].value == 1.0


def test_vlm_counts_broken_replies(fake_vlm):
    assert fake_vlm.ask(np.zeros((40, 20, 3), dtype=np.uint8)) is None
    crops = fake_vlm.to_crops([("a", 1)], [None])
    assert not crops.features.any()


@pytest.mark.parametrize("code, calls", [(500, 3), (404, 1)])
def test_vlm_tries_again_only_after_server_errors(monkeypatch, code, calls):
    probe = object.__new__(vlm.VlmProbe)
    probe.params = vlm.VlmParams()
    seen = []

    def urlopen(request, timeout):
        seen.append(request)
        if len(seen) < 3:
            raise urllib.error.HTTPError(request.full_url, code, "broken", {}, None)
        return io.BytesIO(b"{}")

    monkeypatch.setattr(vlm.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(vlm.time, "sleep", lambda seconds: None)
    if code == 500:
        assert probe.call("/api/chat", {}) == {}
    else:
        with pytest.raises(ValueError, match="404"):
            probe.call("/api/chat", {})
    assert len(seen) == calls


def test_triplet_loss():
    torch = pytest.importorskip("torch")
    from twinshield.probes.trained import triplet_loss

    labels = torch.tensor([0, 0, 1, 1])
    apart = torch.eye(2)[labels]
    assert triplet_loss(apart, labels, 0.3) == 0
    assert triplet_loss(torch.ones(4, 2) / 2**0.5, labels, 0.3) == pytest.approx(0.3)
