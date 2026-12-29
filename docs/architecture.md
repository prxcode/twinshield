# Architecture

## Flow of a run

```
VideoSource -> Clip -> Anonymizer -> PNG files -> SavedSource
     |                                                |
     +--------------------+---------------------------+
                          v
             LeakageProbe and UtilityEvaluator
                          v
                 Metric -> results.json -> report
```

`core/runner.py` runs these steps in order and writes each one to the audit log.

## Folders

| Path | Content |
|---|---|
| `src/twinshield/core` | data types, configs, base classes, registry, runner |
| `src/twinshield/sources` | dataset loaders and the fake dataset |
| `src/twinshield/anonymizers` | ways to hide people |
| `src/twinshield/probes` | attacks |
| `src/twinshield/utility` | usefulness scores |
| `src/twinshield/audit` | hash chained log |
| `src/twinshield/report` | result tables |
| `configs` | one folder per experiment |
| `scripts` | dataset download |
| `licenses` | licenses of code taken from other projects |

## Base classes

They are in `core/interfaces.py`.

| Class | You write | Rule |
|---|---|---|
| `VideoSource` | `cameras`, `clips(camera_id)` | time order, same clips on every call |
| `Anonymizer` | `anonymize(clip)`, and `prepare(source)` or `close()` if needed | same shape and frame ids, do not edit the input |
| `LeakageProbe` | `evaluate(raw, anon)`, and `fit(raw, anon)` if it trains | return a list of `Metric` |
| `UtilityEvaluator` | `evaluate(raw, anon)` | return a list of `Metric` |
| `AuditLogger` | `log(event)`, `verify()` | append only, no person ids |

An anonymizer works on a clip and not on a single frame, so methods that need several frames fit in too. Set `clip_len` and `clip_overlap` in the source config. `prepare` gets the whole video before the first `anonymize`, and `close` is the place to free a model.

A `Metric` can only hold a value when its status is `ok`. If a probe crashes, the run saves it as `failed` with the error text and goes on.

## How synthetic people are made

`anonymizers/synthetic.py` does this for every frame:

1. `core/people.py` finds people with YOLOX-m on the whole image and on six overlapping parts of it. No dataset labels are used. The boxes are cached in the weights folder.
2. Every found person is replaced by the empty background of that camera. The background is the median of all frames, using only pixels where nobody was found. It is made a bit brighter or darker to fit the frame.
3. RTMPose finds the joints of each person in the original frame.
4. Stable Diffusion 1.5 inpainting with a pose ControlNet draws a new person on the empty background. Clothes and hair are picked at random.

The generator only gets the empty background and the joints, never pixels of the real person. `test_generator_never_sees_real_people` checks this. If too few joints are found, the person is only removed.

`scope` in the config decides how long a person keeps the same new look:

| Scope | Same look for |
|---|---|
| `frame` | one frame |
| `track` | one track in one camera |
| `session` | one person in all cameras |

For `track` and `session`, the dataset tells which boxes belong to the same person. A real system would need its own tracker for this.

## Example: add an anonymizer

Create `src/twinshield/anonymizers/gray.py`:

```python
import numpy as np

from twinshield.anonymizers.redact import BoxRedactor


class Gray(BoxRedactor):
    def redact(self, crop: np.ndarray) -> np.ndarray:
        gray = crop.mean(axis=-1, keepdims=True).astype(np.uint8)
        return np.broadcast_to(gray, crop.shape)
```

Add `"gray": "twinshield.anonymizers.gray:Gray"` to the anonymizers in `core/registry.py`. Copy `configs/fixture/blur.yaml`, change both names to `gray`, and run it.

For a new Re-ID attack, subclass `ReidProbe` in `probes/reid.py` and write `embed(crops)`. It gets a list of up to `batch_size` crops and returns one row per crop, each scaled to length 1. `probes/osnet.py` is a short example.

If your component needs model weights, add a `Weights` entry with the download link and SHA-256 hash, and open it with `load_onnx`. Do not commit the file. If the download is a zip, set `member` to the file you need from it.

## Metrics

**mAP:** each person crop is searched among crops from all other cameras. `map_raw` searches original in original, `map_anon` searches anonymized in original, and `map_anon_to_anon` searches anonymized in anonymized.

**Leakage:**

```
leakage = (map_anon - map_chance_anon) / (map_raw - map_chance_raw)
```

It can go a bit below 0 or above 1. If the attack does not beat chance on the original video, leakage is marked `failed`, because a broken attack would make everything look private.

**Trained attacks:** a probe with `attacker: adaptive` gets `fit(raw, anon)` with the training part before it is tested. `trained_osnet` leaves out every test person it has seen in training. Leakage is still measured against the untrained model on original video, so 1 means the same thing for every attack.

**Chance:** `map_chance_raw` and `map_chance_anon` are the mAP of the same search when it uses crops of other people from the same camera. The usual formula for a random order is too low here, because crops of one person look alike and end up next to each other in the ranking. v0.1 used that formula, so its leakage is a little higher.

**Trajectory:** `trajectory.idf1_*` tells how many boxes end up with the right person when tracks from all cameras are joined, using only the place (`motion`), only the look (`look`) or both. `idf1_no_attack` is the score without joining anything.

**VLM:** the model answers fixed questions about clothes and bags. `vlm.kappa_*` is Cohen's kappa between its answers on the original and on the anonymized crop, 0 means no better than random. The answers are also used to search for the same person in other cameras.

**Tracking utility:** IDF1 of a simple tracker inside each camera, using boxes from the detector.

**Trade-off:** `twinshield pareto` takes the strongest appearance attack of each run and compares it with a utility score. `trajectory` has its own column, because hiding how people look cannot stop it.

**Comparing two runs:** `twinshield compare` tests the difference in leakage of two runs. Both runs get the same resampled people in each bootstrap draw, so it can see smaller differences than two separate intervals. It reads `per_person.json`. `trajectory` is not included, because it gives one score for all people together.

**Coverage:** `coverage.partly_visible` is the share of labelled people with less than 90% of their box hidden, and `coverage.fully_visible` the share with less than 10%. An anonymizer has to put the areas it changed in `clip.meta["hidden"]`.

**Intervals:** 95% bootstrap over people. Crops of one person are not independent, so resampling crops would make the interval too narrow.

**Detection utility:** average precision at IoU 0.5 of a YOLOX-tiny person detector against the true boxes. `detection.relative` is the score on anonymized video divided by the score on the original.

**Motion utility:** moving pixels are found by comparing each frame with the median background, then compared with the true boxes. `motion.relative` is the score on anonymized video divided by the score on the original.
