# twinshield

twinshield measures how well anonymized surveillance video really hides people.

Blurring a person can look safe but still let someone follow them from camera to camera by their clothes. twinshield hides people in multi-camera video, attacks the result, and reports two things:

- **Leakage:** how well an attacker can still match a person across cameras. 0 means random guessing, 1 means as easy as on the original video.
- **Utility:** how useful the video still is, compared to the original.

Every run also writes an audit log of which frames were read and changed.

## Status

v0.1 is the baseline. It works from start to end on a fake dataset and on real WILDTRACK frames. Stronger attacks, synthetic people, a simulator and an audit UI are planned in [docs/roadmap.md](docs/roadmap.md).

| Type | Name in config | What it is |
|---|---|---|
| anonymizer | `blur`, `pixelate`, `solid`, `none` | `none` changes nothing and is used as a check |
| probe | `color_reid` | compares clothing colours |
| probe | `osnet` | OSNet x0.25, a neural network trained for re-identification |
| utility | `motion` | finds moving people without a neural network |
| utility | `detection` | YOLOX-tiny person detector |

## First results

20 WILDTRACK frames from 7 cameras, 70 people. Brackets show the 95% interval over people.

| Method | OSNet leakage | Colour leakage | Detection, relative to original |
|---|---|---|---|
| none | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 1.00 |
| blur | 0.05 (0.01 to 0.09) | 0.43 (0.11 to 0.71) | 0.02 |
| pixelate | 0.02 (-0.01 to 0.05) | 0.72 (0.41 to 1.02) | 0.15 |
| solid | 0.00 (-0.02 to 0.03) | 0.26 (-0.08 to 0.85) | 0.00 |

- On the original video OSNet reaches 0.265 mAP and random guessing gives 0.038. The colour attack only reaches 0.057, so it is weak here and its intervals are wide.
- Blur and pixelate stop this OSNet almost completely, but it has never seen blurred people. An attacker trained on them may do much better, which is what v0.2 will test.
- All three methods also make people nearly impossible to detect, so the video loses most of its use. Making synthetic people instead is the plan for v0.3.

This is a small sample from one place. To get the same numbers, download the frames as shown in [Using WILDTRACK](#using-wildtrack) and run the four `configs/wildtrack_subset_*.yaml` files.

## Quick start

You need Python 3.11 or newer. No GPU is needed, and this part needs no dataset.

```
git clone https://github.com/prxcode/twinshield.git
cd twinshield
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on Linux and macOS. Then:

```
pip install -e .
twinshield fixture data/fixture
twinshield run configs/fixture_none.yaml configs/fixture_blur.yaml configs/fixture_pixelate.yaml configs/fixture_solid.yaml
twinshield report runs
```

`fixture` draws a small fake dataset with coloured figures walking in three cameras. Its scores only show that the pipeline works. They say nothing about real footage.

## Commands

| Command | What it does |
|---|---|
| `twinshield fixture DIR` | makes the fake dataset |
| `twinshield check CONFIG` | counts frames, boxes and people in a dataset |
| `twinshield run CONFIG...` | anonymizes, attacks and scores |
| `twinshield report RUNS_DIR` | prints a table of all runs, `--out FILE` saves it |
| `twinshield verify RUN_DIR` | checks if the audit log was changed |

Each run gets its own folder:

```
runs/<run_id>/
  results.json     config and metrics
  audit.jsonl      log of every step
  anon/            anonymized frames
    index.json     boxes and track ids
    labels.json    true person ids, delete this before sharing the frames
```

## Using WILDTRACK

The neural attack and the detector need one more package. The two model files (21 MB) are downloaded on first use to `~/.cache/twinshield`. Set `TWINSHIELD_WEIGHTS` to use another folder.

```
pip install -e ".[models]"
```

To try it on real video, get 20 frames from all 7 cameras (about 340 MB):

```
python scripts/wildtrack_subset.py data/Wildtrack_subset
twinshield run configs/wildtrack_subset_blur.yaml
```

For the full dataset, unzip it from the [EPFL page](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/) to `data/Wildtrack_dataset` and use `configs/wildtrack_blur.yaml`.

This repo does not include any dataset. Follow the terms of the dataset you use, and do not publish its frames without permission.

## Limits

- A low score only means these two attacks failed. It does not prove that a video is safe.
- People are hidden using the boxes from the dataset. WILDTRACK only labels people inside a marked area, so people further away stay visible and are not counted as leaks.
- The attacks are not trained on anonymized video. That comes in v0.2.
- The splits are by time, so the same person can be in train and test. This does not affect v0.1 because nothing is trained.
- The audit log shows accidental or careless edits. Someone who can rewrite both the log and `results.json` can still fake it.
- The scores are technical measurements. They do not show that a system follows GDPR, UAE PDPL or any other law.

## Contributing

Forks and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/architecture.md](docs/architecture.md).

## License

Copyright (C) 2026 prxcode

twinshield is licensed under the [GNU AGPL v3 or later](LICENSE). You can use, change and share it. If you share a changed version, or let people use one over a network, you must keep the copyright notice and give those users your source code under the same license.

If you use it in research, please cite it using [CITATION.cff](CITATION.cff).

Model files are not part of this repo and have their own licenses: [OSNet](https://github.com/KaiyangZhou/deep-person-reid) is MIT and [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) is Apache 2.0.
