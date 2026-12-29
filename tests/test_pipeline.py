import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from twinshield.cli import main
from twinshield.core.config import AnonymizerConfig, RunConfig, SourceConfig
from twinshield.core.registry import lookup
from twinshield.core.runner import open_source, run
from twinshield.probes.reid import Crops, rank
from twinshield.report.compare import make_compare
from twinshield.report.pareto import Point, best_points
from twinshield.sources.fixture import make_fixture


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("data") / "fixture"
    make_fixture(root)
    return root


def make_config(data, out, method="blur", **extra):
    return RunConfig(
        name=method,
        out_dir=out,
        source={"name": "saved", "root": data},
        anonymizer={"name": method},
        probes=[{"name": "color_reid"}],
        utility=[{"name": "motion"}],
        **extra,
    )


def results(run_dir):
    data = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    return {m["name"]: m for m in data["metrics"]}


def test_no_op_leaks_everything(data, tmp_path):
    found = results(run(make_config(data, tmp_path, "none")))
    assert found["color_reid.leakage"]["value"] == pytest.approx(1.0, abs=0.01)
    assert found["motion.relative"]["value"] == pytest.approx(1.0, abs=1e-9)
    # the attacker has to work on raw video or the other numbers mean nothing
    assert found["color_reid.map_raw"]["ci_low"] > 3 * found["color_reid.map_chance_raw"]["value"]


def test_solid_hides_more_than_blur(data, tmp_path):
    blur = results(run(make_config(data, tmp_path, "blur")))["color_reid.leakage"]["value"]
    solid = results(run(make_config(data, tmp_path, "solid")))["color_reid.leakage"]["value"]
    assert solid < blur


def test_same_config_gives_same_numbers(data, tmp_path):
    cfg = make_config(data, tmp_path, "pixelate")
    assert results(run(cfg)) == results(run(cfg))


def test_compare_uses_the_same_people(data, tmp_path):
    blur, solid = (run(make_config(data, tmp_path, m)) for m in ("blur", "solid"))
    rows = make_compare(blur, solid).splitlines()
    values = rows[2].replace("(", "").replace(")", "").replace("to", "").replace("|", "").split()
    name, first, second, difference, low, high = values
    assert name == "color_reid"
    assert float(first) == pytest.approx(results(blur)["color_reid.leakage"]["value"], abs=0.001)
    assert float(difference) == pytest.approx(float(first) - float(second), abs=0.002)
    assert 0 < float(low) < float(high)
    assert "0.000 (0.000 to 0.000)" in make_compare(blur, blur)


def test_shared_files_have_no_ids_or_paths(data, tmp_path):
    run_dir = run(make_config(data, tmp_path))
    assert "person" not in (run_dir / "anon" / "index.json").read_text(encoding="utf-8")
    assert data.as_posix() not in (run_dir / "results.json").read_text(encoding="utf-8")
    assert "root" not in json.loads((run_dir / "results.json").read_text())["config"]["source"]


def test_verify_finds_edits_and_cuts(data, tmp_path):
    run_dir = run(make_config(data, tmp_path))
    log = run_dir / "audit.jsonl"
    text = log.read_bytes()
    assert main(["verify", str(run_dir)]) == 0
    log.write_bytes(text.replace(b"cam1", b"cam9", 1))
    assert main(["verify", str(run_dir)]) == 1
    log.write_bytes(b"\n".join(text.splitlines()[:-1]) + b"\n")
    assert main(["verify", str(run_dir)]) == 1


def test_broken_probe_is_reported_as_failed(data, tmp_path):
    cfg = make_config(data, tmp_path)
    cfg = cfg.model_copy(
        update={"source": SourceConfig(name="saved", root=data, cameras=("cam1",))}
    )
    metric = results(run(cfg))["color_reid"]
    assert metric["status"] == "failed" and metric["value"] is None


def test_typo_in_config_fails_before_running(data, tmp_path):
    with pytest.raises(ValueError, match="choose from"):
        run(make_config(data, tmp_path, "blurr"))
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("method", ["blur", "pixelate", "solid"])
def test_redaction_keeps_input_and_background(data, method):
    clip = next(open_source(SourceConfig(name="saved", root=data)).clips("cam1"))
    before = clip.images.copy()
    cfg = AnonymizerConfig(name=method, params={"pad": 0})
    out = lookup("anonymizer", method)(cfg, 0).anonymize(clip)
    assert np.array_equal(clip.images, before)
    inside = np.zeros(before.shape[1:3], dtype=bool)
    for box in clip.boxes[0]:
        x1, y1, x2, y2 = map(int, box.xyxy)
        inside[y1:y2, x1:x2] = True
    assert np.array_equal(out.images[0][~inside], before[0][~inside])
    assert (out.images[0][inside] != before[0][inside]).any(axis=-1).mean() > 0.9


def test_clips_cover_every_frame_with_overlap(data):
    cfg = SourceConfig(name="saved", root=data, split="all", clip_len=16, clip_overlap=4)
    clips = list(open_source(cfg).clips("cam1"))
    assert sorted({f for c in clips for f in c.frame_ids}) == list(range(40))
    assert clips[0].frame_ids[-4:] == clips[1].frame_ids[:4]


def test_splits_do_not_share_frames(data):
    parts = [
        {
            f
            for c in open_source(SourceConfig(name="saved", root=data, split=s)).clips("cam1")
            for f in c.frame_ids
        }
        for s in ("train", "val", "test")
    ]
    assert sum(map(len, parts)) == len(set.union(*parts)) == 40


def test_equal_scores_rank_at_chance():
    people = np.repeat(np.arange(10), 40)
    crops = Crops(np.ones((400, 4)), people, np.tile(["a", "b"], 200))
    found = rank(crops, crops, seed=0)
    assert found.ap.mean() == pytest.approx(found.chance.mean(), abs=0.01)


def test_wildtrack_layout(tmp_path):
    (tmp_path / "annotations_positions").mkdir()
    for cam in ("C1", "C2"):
        (tmp_path / "Image_subsets" / cam).mkdir(parents=True)
    hidden = {"xmin": -1, "ymin": -1, "xmax": -1, "ymax": -1}
    for i in range(10):
        stem = f"{i * 5:08d}"
        views = [
            {"viewNum": 0, "xmin": 5, "ymin": 5, "xmax": 15, "ymax": 35},
            {"viewNum": 1, **hidden},
        ]
        people = [{"personID": 122, "positionID": 1, "views": views}]
        (tmp_path / "annotations_positions" / f"{stem}.json").write_text(json.dumps(people))
        for cam in ("C1", "C2"):
            Image.new("RGB", (40, 40)).save(tmp_path / "Image_subsets" / cam / f"{stem}.png")
    source = open_source(SourceConfig(name="wildtrack", root=tmp_path, split="all"))
    first, second = (list(source.clips(c)) for c in source.cameras)
    assert [c.frame_ids[0] for c in first] == list(range(0, 50, 5))
    assert first[0].boxes[0][0].person_id == 122
    assert first[0].boxes[0][0].xyxy == (5, 5, 15, 35)
    assert second[0].boxes[0] == []


def test_report_shows_missing_as_not_run(data, tmp_path, capsys):
    run(make_config(data, tmp_path, "blur"))
    run(make_config(data, tmp_path, "solid").model_copy(update={"utility": ()}))
    assert main(["report", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "color_reid.leakage" in text and "not_run" in text


def test_pareto_uses_the_strongest_attack(data, tmp_path, capsys):
    for method in ("none", "blur", "solid"):
        run(make_config(data, tmp_path, method))
    assert main(["pareto", str(tmp_path), "--utility", "motion.relative"]) == 0
    rows = [r for r in capsys.readouterr().out.splitlines() if "-2" in r and "| yes |" in r]
    assert any("none-" in r for r in rows) and any("solid-" in r for r in rows)


def test_pareto_leaves_out_failed_runs(data, tmp_path, capsys):
    run(make_config(data, tmp_path, "blur"))
    cfg = make_config(data, tmp_path, "solid")
    one = SourceConfig(name="saved", root=data, cameras=("cam1",))
    run(cfg.model_copy(update={"source": one}))
    assert main(["pareto", str(tmp_path), "--utility", "motion.relative"]) == 0
    assert "- solid-" in capsys.readouterr().out


def test_best_points():
    good, worse, other = (
        Point("a", 0.1, "x", 0.5),
        Point("b", 0.2, "x", 0.5),
        Point("c", 0.9, "x", 1),
    )
    assert best_points([good, worse, other]) == {good, other}


def test_every_config_can_be_loaded():
    configs = list(Path("configs").glob("*/*.yaml"))
    assert configs
    for path in configs:
        RunConfig.from_yaml(path)


@pytest.mark.parametrize(("size", "overlap"), [(1, 0), (5, 0), (7, 3), (16, 15), (100, 0)])
def test_every_clip_has_the_right_images(data, size, overlap):
    whole = next(
        open_source(SourceConfig(name="saved", root=data, split="all", clip_len=40)).clips("cam1")
    )
    cfg = SourceConfig(name="saved", root=data, split="all", clip_len=size, clip_overlap=overlap)
    for clip in open_source(cfg).clips("cam1"):
        assert np.array_equal(clip.images, whole.images[clip.frame_ids])
