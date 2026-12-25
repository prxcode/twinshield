# twinshield

twinshield measures how well anonymized surveillance video really hides people.

Blurring a person can look safe but still let someone follow them from camera to camera by their clothes. twinshield hides people in multi-camera video, attacks the result, and reports two things:

- **Leakage:** how well an attacker can still match a person across cameras. 0 means random guessing, 1 means as easy as on the original video.
- **Utility:** how useful the video still is, compared to the original.

Every run also writes an audit log of which frames were read and changed.

## Status

This is early work towards v0.1.

| Part | State |
|---|---|
| Blur, pixelate and solid fill | works |
| Clothing colour Re-ID attack | works |
| Motion based utility score | works |
| Audit log and report | works |
| WILDTRACK loader | written, only tested on made-up files in the same layout |
| Neural Re-ID attack and person detector | not started, needed for v0.1 |
| Stronger attacks, diffusion, simulator, audit UI | planned, see [docs/roadmap.md](docs/roadmap.md) |

The colour attack is a simple baseline. A low score against it does not mean a video is safe.

## Quick start

You need Python 3.11 or newer. No GPU and no dataset download is needed.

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

Get the dataset from the [EPFL page](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/) and unzip it to `data/Wildtrack_dataset`, so that it has `Image_subsets` and `annotations_positions` inside. Then:

```
twinshield check configs/wildtrack_blur.yaml
twinshield run configs/wildtrack_blur.yaml
```

This repo does not include any dataset. Follow the terms of the dataset you use.

## Limits

- People are hidden using the true boxes from the dataset. A real system would also miss some people.
- The splits are by time, so the same person can be in train and test. This does not affect v0.1 because nothing is trained.
- The audit log shows accidental or careless edits. Someone who can rewrite both the log and `results.json` can still fake it.
- The scores are technical measurements. They do not show that a system follows GDPR, UAE PDPL or any other law.

## Contributing

Forks and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/architecture.md](docs/architecture.md).

## License

Copyright (C) 2026 prxcode

twinshield is licensed under the [GNU AGPL v3 or later](LICENSE). You can use, change and share it. If you share a changed version, or let people use one over a network, you must keep the copyright notice and give those users your source code under the same license.

If you use it in research, please cite it using [CITATION.cff](CITATION.cff).
