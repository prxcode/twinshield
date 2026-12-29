# twinshield

twinshield measures how well anonymized surveillance video really hides people.

Blurring a person can look safe but still let someone follow them from camera to camera by their clothes. twinshield hides people in multi-camera video, attacks the result, and reports two things:

- **Leakage:** how well an attacker can still match a person across cameras. 0 means random guessing, 1 means as easy as on the original video.
- **Utility:** how useful the video still is, compared to the original.

Every run also writes an audit log of which frames were read and changed.

**Main result so far:** blur and pixelate look safe until the attacker trains on them. Solid fill hides how people look, but then a detector finds nobody. Replacing each person with a generated one leaks much less than blur and pixelate, and a detector still finds the people. No method here hides where people walk.

| | Original | Blur | Pixelate | Solid | Synthetic |
|---|---|---|---|---|---|
| Example | ![original](docs/images/none.png) | ![blur](docs/images/blur.png) | ![pixelate](docs/images/pixelate.png) | ![solid](docs/images/solid.png) | ![synthetic](docs/images/synthetic.png) |
| Leakage, trained attacker | 1.23 | 0.36 | 0.64 | 0.00 | 0.10 |
| People still detected, compared to original | 100% | 1% | 17% | 0% | 101% |

The images are from the fake dataset. In the last one the pose was written by hand, because the fake figures do not look like people to the pose model. The scores are from 20 real WILDTRACK frames, and `synthetic` keeps the same look for a person in one camera, see [Results](#results).

## What it can do

| Type | Name in config | What it is |
|---|---|---|
| anonymizer | `blur`, `pixelate`, `solid`, `none` | `none` changes nothing and is used as a check |
| anonymizer | `synthetic` | removes each person and draws a generated one in the same pose |
| attack | `color_reid` | compares clothing colours |
| attack | `osnet` | OSNet x0.25, trained for re-identification but not on hidden people |
| attack | `trained_osnet` | OSNet x1.0, trained on original and anonymized video |
| attack | `trajectory` | follows people by their place on the floor and their look |
| attack | `vlm` | asks a local vision language model about clothes and bags |
| utility | `motion` | finds moving people without a neural network |
| utility | `detection` | YOLOX-tiny person detector |
| utility | `tracking` | follows people inside one camera |
| check | `coverage` | counts people who were not fully hidden |

A simulator and an audit UI are planned in [docs/roadmap.md](docs/roadmap.md).

## Results

Leakage on 20 WILDTRACK frames from 7 cameras with 70 people. Brackets show the 95% interval over people. Every method except `none` had to find the people itself.

| Method | OSNet, not trained on it | OSNet, trained on it | VLM | Place and look |
|---|---|---|---|---|
| none | 1.00 (1.00 to 1.00) | 1.23 (1.15 to 1.33) | 1.00 (1.00 to 1.00) | 1.00 |
| blur | 0.03 (0.02 to 0.05) | 0.36 (0.20 to 0.51) | 0.12 (0.03 to 0.21) | 0.87 |
| pixelate | 0.02 (0.01 to 0.03) | 0.64 (0.48 to 0.79) | 0.15 (0.03 to 0.29) | 0.90 |
| solid | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.01 (-0.02 to 0.04) | 0.95 |
| synthetic, new look every frame | 0.00 (-0.01 to 0.00) | 0.11 (0.08 to 0.15) | 0.01 (-0.08 to 0.11) | 0.96 |
| synthetic, same look in one camera | 0.00 (-0.02 to 0.02) | 0.10 (0.07 to 0.12) | 0.10 (-0.02 to 0.28) | 0.97 |
| synthetic, same look in all cameras | 0.00 (-0.02 to 0.01) | 0.07 (0.05 to 0.10) | 0.04 (-0.05 to 0.15) | 1.03 |

Utility compared to the original video. Tracking uses 40 other frames in a row.

| Method | Detection | Tracking | People not fully hidden |
|---|---|---|---|
| none | 1.00 | 1.00 | all visible |
| blur | 0.01 | 0.03 | 1.3% |
| pixelate | 0.17 | 0.14 | 1.3% |
| solid | 0.00 | 0.00 | 1.3% |
| synthetic, new look every frame | 1.01 | not tested | 1.3% |
| synthetic, same look in one camera | 1.01 | 1.07 | 1.3% |
| synthetic, same look in all cameras | 1.01 | not tested | 1.3% |

What this shows:

- Synthetic people leak much less than pixelate. For the trained attacker the difference is -0.54 (-0.69 to -0.39), tested on the same people with `twinshield compare`. Compared to blur it is -0.26 (-0.40 to -0.11). For the VLM the differences are too small to be sure.
- The trained attacker still beats chance on synthetic people. This is not because of people the detector missed, since `solid` hides the same areas and leaks 0.00. The new people keep the pose and size of the real ones, so that is the likely reason.
- Keeping the same look in all cameras does not leak more about the original video. But it lets anyone join the hidden video with itself: searching hidden people among hidden people gives 0.168 mAP, compared to 0.066 for one camera and 0.072 for every frame. Chance is about 0.05.
- No method stops an attacker who knows where people stand. Synthetic people are not better than blur or pixelate here.
- Solid fill stops every attack on looks, but nothing is left for the detector.
- 1.3% of the labelled people had less than 90% of their box hidden, and 0.3% were almost not hidden at all.
- `trained_osnet` is above 1 on the original video because leakage is measured against the untrained model, and training on this scene helps.
- The VLM is a weak attacker here. It reaches 0.083 mAP on the original video and chance is 0.033.
- `trained_osnet` is tested on 58 people it has not seen. `Place and look` has no interval.

If people are hidden using the true boxes of the dataset, as in `configs/attacks`, the trained attacker gets 0.46 for blur, 0.77 for pixelate and 0.00 for solid.

This is a small sample from one place. To repeat it, get the frames as shown in [Using WILDTRACK](#using-wildtrack) and run the files in `configs/synthetic` and `configs/tracking`.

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
| `twinshield pareto RUNS_DIR` | compares leakage against utility, `--utility NAME` picks the score, for example `motion.relative` |
| `twinshield compare RUN_A RUN_B` | tests if one run leaks less than the other on the same people |
| `twinshield verify RUN_DIR` | checks if the audit log was changed |

Each run gets its own folder:

```
runs/<run_id>/
  results.json     config and metrics
  per_person.json  one score per true person id for `compare`, do not share it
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
| `configs/synthetic` | `models` and `synthetic` extras, test and training frames, Ollama, GPU | 15 to 25 minutes, about 80 for generated people |

Install the extras you need:

```
pip install -e ".[models]"
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[synthetic]"
```

The second line is for `trained_osnet` and `synthetic` and gets PyTorch with GPU support. The third line is only for `synthetic`, which also downloads 3 GB of models on first use and needs about 5 GB of free GPU memory. For the `vlm` attack, install [Ollama](https://ollama.com) and run `ollama pull qwen3-vl:4b-instruct` (3.3 GB). The model runs on your own machine, so no image leaves it.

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
- `configs/wildtrack` and `configs/attacks` hide people using the boxes from the dataset. WILDTRACK only labels people inside a marked area, so people further away stay visible and are not counted as leaks.
- `configs/synthetic` finds people itself and can miss some, mostly people cut off at the edge of the image. `coverage` counts them.
- Shadows and reflections of the real people stay in the video.
- Generated people keep the place, size and pose of the real person. Up close, faces and hands can look wrong.
- For `track` and `session`, the dataset tells which boxes belong to the same person. A real system would need its own tracker and would make mistakes.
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

Model files are not part of this repo and have their own licenses:

| Model | Used for | License |
|---|---|---|
| [OSNet](https://github.com/KaiyangZhou/deep-person-reid) | attacks | MIT |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | finding people | Apache 2.0 |
| [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | finding joints | Apache 2.0 |
| [Stable Diffusion 1.5 inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) | drawing people | CreativeML OpenRAIL-M |
| [ControlNet openpose](https://huggingface.co/lllyasviel/control_v11p_sd15_openpose) | drawing people | OpenRAIL |
| [LCM LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) | drawing people | OpenRAIL++ |
| [TAESD](https://huggingface.co/madebyollin/taesd) | drawing people | MIT |

The OpenRAIL licenses have rules on what the models may be used for. Read them before you use `synthetic`.
