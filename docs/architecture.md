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
| `configs` | one YAML file per experiment |

## Base classes

They are in `core/interfaces.py`.

| Class | You write | Rule |
|---|---|---|
| `VideoSource` | `cameras`, `clips(camera_id)` | time order, same clips on every call |
| `Anonymizer` | `anonymize(clip)` | same shape and frame ids, do not edit the input |
| `LeakageProbe` | `evaluate(raw, anon)` | return a list of `Metric` |
| `UtilityEvaluator` | `evaluate(raw, anon)` | return a list of `Metric` |
| `AuditLogger` | `log(event)`, `verify()` | append only, no person ids |

An anonymizer works on a clip and not on a single frame, so methods that need several frames fit in too. Set `clip_len` and `clip_overlap` in the source config.

A `Metric` can only hold a value when its status is `ok`. If a probe crashes, the run saves it as `failed` with the error text and goes on.

## Example: add an anonymizer

Create `src/twinshield/anonymizers/gray.py`:

```python
import numpy as np

from twinshield.anonymizers.redact import BoxRedactor
from twinshield.core.registry import register


@register("anonymizer", "gray")
class Gray(BoxRedactor):
    def redact(self, crop: np.ndarray) -> np.ndarray:
        gray = crop.mean(axis=-1, keepdims=True).astype(np.uint8)
        return np.broadcast_to(gray, crop.shape)
```

Add `"twinshield.anonymizers.gray"` to `MODULES` in `core/registry.py`. Copy `configs/fixture_blur.yaml`, change both names to `gray`, and run it.

For a new Re-ID attack, subclass `ReidProbe` in `probes/reid.py` and write `embed(crops)`. It gets a list of up to `batch_size` crops and returns one row per crop, each scaled to length 1. `probes/osnet.py` is a short example.

If your component needs model weights, add a `Weights` entry with the download link and SHA-256 hash, and open it with `load_onnx`. Do not commit the file.

## Metrics

**mAP:** each person crop is searched among crops from all other cameras. `map_raw` searches original in original, `map_anon` searches anonymized in original, and `map_anon_to_anon` searches anonymized in anonymized.

**Leakage:**

```
leakage = (map_anon - map_chance) / (map_raw - map_chance)
```

It can go a bit below 0 or above 1. If the attack does not beat chance on the original video, leakage is marked `failed`, because a broken attack would make everything look private.

**Intervals:** 95% bootstrap over people. Crops of one person are not independent, so resampling crops would make the interval too narrow.

**Detection utility:** average precision at IoU 0.5 of a YOLOX-tiny person detector against the true boxes. `detection.relative` is the score on anonymized video divided by the score on the original.

**Motion utility:** moving pixels are found by comparing each frame with the median background, then compared with the true boxes. `motion.relative` is the score on anonymized video divided by the score on the original.
