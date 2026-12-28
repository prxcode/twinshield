# twinshield

twinshield measures how well anonymized surveillance video really hides people.

Blurring a person can look safe but still let someone follow them from camera to camera by their clothes. twinshield hides people in multi-camera video, attacks the result, and reports two things:

- **Leakage:** how well an attacker can still match a person across cameras. 0 means random guessing, 1 means as easy as on the original video.
- **Utility:** how useful the video still is, compared to the original.

Every run also writes an audit log of which frames were read and changed.

**Main result so far:** blur and pixelate look safe until the attacker trains on them. Solid fill hides how people look, but then a detector finds nobody. None of the three hides where people walk.

| | Original | Blur | Pixelate | Solid |
|---|---|---|---|---|
| Example | ![original](docs/images/none.png) | ![blur](docs/images/blur.png) | ![pixelate](docs/images/pixelate.png) | ![solid](docs/images/solid.png) |
| Leakage, trained attacker | 1.23 | 0.46 | 0.77 | 0.00 |
| People still detected, compared to original | 100% | 2% | 15% | 0% |

The images are from the fake dataset. The scores are from 20 real WILDTRACK frames, see [Results](#results).

## What it can do

| Type | Name in config | What it is |
|---|---|---|
| anonymizer | `blur`, `pixelate`, `solid`, `none` | `none` changes nothing and is used as a check |
| attack | `color_reid` | compares clothing colours |
| attack | `osnet` | OSNet x0.25, trained for re-identification but not on hidden people |
| attack | `trained_osnet` | OSNet x1.0, trained on original and anonymized video |
| attack | `trajectory` | follows people by their place on the floor and their look |
| attack | `vlm` | asks a local vision language model about clothes and bags |
| utility | `motion` | finds moving people without a neural network |
| utility | `detection` | YOLOX-tiny person detector |
| utility | `tracking` | follows people inside one camera |

Synthetic people, a simulator and an audit UI are planned in [docs/roadmap.md](docs/roadmap.md).

## Results

Leakage on 20 WILDTRACK frames from 7 cameras with 70 people. Brackets show the 95% interval over people.

| Method | OSNet, not trained on it | OSNet, trained on it | VLM | Place and look |
|---|---|---|---|---|
| none | 1.00 | 1.23 (1.15 to 1.33) | 1.00 | 1.00 |
| blur | 0.04 (0.01 to 0.06) | 0.46 (0.34 to 0.57) | 0.10 (-0.02 to 0.23) | 0.92 |
| pixelate | 0.01 (0.00 to 0.02) | 0.77 (0.66 to 0.88) | 0.14 (0.02 to 0.30) | 0.93 |
| solid | 0.00 | 0.00 | 0.01 (-0.01 to 0.03) | 0.95 |

Utility compared to the original video. Tracking uses 40 other frames in a row.

| Method | Detection | Tracking |
|---|---|---|
| none | 1.00 | 1.00 |
| blur | 0.02 | 0.13 |
| pixelate | 0.15 | 0.27 |
| solid | 0.00 | 0.00 |

- Blur and pixelate look safe against an attacker that has never seen them. After training on hidden people, the attacker gets back about half of the leakage for blur and three quarters for pixelate.
- `trained_osnet` is above 1 on the original video because leakage is measured against the untrained model, and training on this scene helps.
- Solid fill stops every attack on looks, but nothing is left for the detector.
- No method stops an attacker who knows where people stand. Place alone is enough to join most tracks between cameras.
- The VLM is a weak attacker here. It reaches 0.083 mAP on the original video and chance is 0.033. For blur its interval includes 0, so it does not show a leak.
- `trained_osnet` is tested on 58 people it has not seen. `Place and look` has no interval.

This is a small sample from one place. To repeat it, get the frames as shown in [Using WILDTRACK](#using-wildtrack) and run the files in `configs/attacks` and `configs/tracking`.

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
twinshield run configs/fixture/none.yaml configs/fixture/blur.yaml configs/fixture/pixelate.yaml configs/fixture/solid.yaml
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
| `twinshield pareto RUNS_DIR` | compares leakage against utility, `--utility NAME` picks the score |
| `twinshield verify RUN_DIR` | checks if the audit log was changed |

Each run gets its own folder:

```
runs/<run_id>/
  results.json     config and metrics
  audit.jsonl      log of every step
  anon/            anonymized frames, anon_train/ is the same for training video
    index.json     boxes and track ids
    labels.json    true person ids, delete this before sharing the frames
```

## Using WILDTRACK

The `configs` folder has one folder per experiment, with one file for each method:

| Folder | Needs | Time for one file on a laptop with an RTX 4070 |
|---|---|---|
| `configs/fixture` | nothing | a few seconds |
| `configs/wildtrack` | `models` extra, test frames | about 1 minute |
| `configs/tracking` | `models` extra, frames in a row | about 1 minute |
| `configs/attacks` | `models` and `train` extras, test and training frames, Ollama, GPU | 15 to 25 minutes |

Install the extras you need:

```
pip install -e ".[models]"
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

The second line is only for `trained_osnet` and gets PyTorch with GPU support. For the `vlm` attack, install [Ollama](https://ollama.com) and run `ollama pull qwen3-vl:4b-instruct` (3.3 GB). The model runs on your own machine, so no image leaves it.

This script gets only the frames you need, without the full 7 GB dataset:

```
python scripts/wildtrack_subset.py data/Wildtrack_subset
python scripts/wildtrack_subset.py data/Wildtrack_subset --part train --frames 60
python scripts/wildtrack_subset.py data/Wildtrack_dense --dense --frames 40
```

The first line is about 340 MB, the second 1 GB and the third 700 MB. Then run a config:

```
twinshield run configs/wildtrack/blur.yaml
```

Model files are downloaded on first use to `~/.cache/twinshield`. Set `TWINSHIELD_WEIGHTS` to use another folder. To use the full dataset, unzip it from the [EPFL page](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/) and change `root` in the config.

This repo does not include any dataset. Follow the terms of the dataset you use, and do not publish its frames without permission.

## Limits

- A low score only means these attacks failed. It does not prove that a video is safe.
- People are hidden using the boxes from the dataset. WILDTRACK only labels people inside a marked area, so people further away stay visible and are not counted as leaks.
- All real results come from one place and one day. Other scenes may give other numbers.
- `trajectory` gets the dataset boxes with 0.5 m of random error, and the camera calibration. A real attacker would have to detect people first.
- `vlm` has no hand made labels to compare with. It checks if the model gives the same answers on the original and the anonymized crop.
- `trained_osnet` is only tested on people who are not in its training video.
- The audit log shows accidental or careless edits. Someone who can rewrite both the log and `results.json` can still fake it.
- The scores are technical measurements. They do not show that a system follows GDPR, UAE PDPL or any other law.

## Contributing

Forks and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/architecture.md](docs/architecture.md).

## License

Copyright (C) 2026 prxcode

twinshield is licensed under the [GNU AGPL v3 or later](LICENSE). You can use, change and share it. If you share a changed version, or let people use one over a network, you must keep the copyright notice and give those users your source code under the same license.

If you use it in research, please cite it using [CITATION.cff](CITATION.cff).

Model files are not part of this repo and have their own licenses: [OSNet](https://github.com/KaiyangZhou/deep-person-reid) is MIT and [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) is Apache 2.0.
