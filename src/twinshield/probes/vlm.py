from __future__ import annotations

import base64
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
from itertools import pairwise

import numpy as np
from PIL import Image
from pydantic import Field

from twinshield.core.config import ProbeConfig
from twinshield.core.interfaces import VideoSource
from twinshield.core.types import Metric
from twinshield.core.weights import weights_dir
from twinshield.probes.reid import Crops, ReidParams, ReidProbe, labelled_crops

COLORS = "black white gray red orange yellow green blue purple pink brown beige".split()
# only clothes and carried things, no questions about age, gender, race or religion
QUESTIONS = {
    "upper_color": COLORS,
    "lower_color": COLORS,
    "upper_type": ["coat_or_jacket", "sweater_or_shirt", "tshirt", "dress"],
    "lower_type": ["long_trousers", "shorts", "skirt_or_dress"],
    "bag": ["none", "backpack", "shoulder_or_hand_bag", "suitcase"],
    "hat": ["yes", "no"],
}
UNCLEAR = "unclear"
RETRY_WAITS = (2, 10, 30)
SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "string", "enum": [*v, UNCLEAR]} for k, v in QUESTIONS.items()},
    "required": list(QUESTIONS),
}
PROMPT = (
    "This is a crop of one person from a surveillance camera. It may be blurred or changed. "
    "Describe the clothes and carried items of the main person. Give your best guess if there is "
    f"any hint, and answer {UNCLEAR} only if there is none. Reply in JSON."
)


class VlmParams(ReidParams):
    model: str = "qwen3-vl:4b-instruct"
    # the name localhost costs 2 seconds per call on Windows
    url: str = "http://127.0.0.1:11434"
    crop_height: int = Field(default=384, ge=64)


def kappa(first: np.ndarray, second: np.ndarray) -> float:
    """Cohen's kappa: agreement above what random answers would give."""
    labels = np.union1d(first, second)
    agree = float((first == second).mean())
    chance = float(sum((first == x).mean() * (second == x).mean() for x in labels))
    return 0.0 if chance == 1 else (agree - chance) / (1 - chance)


class VlmProbe(ReidProbe):
    """Asks a local vision language model what people wear, then searches by the answers."""

    Params = VlmParams

    def __init__(self, cfg: ProbeConfig, seed: int) -> None:
        super().__init__(cfg, seed)
        models = {m["name"]: m["digest"] for m in self.call("/api/tags")["models"]}
        if self.params.model not in models:
            raise ValueError(f"model not found, run: ollama pull {self.params.model}")
        self.digest = models[self.params.model][:12]
        self.cache_file = weights_dir() / "vlm_answers.jsonl"
        self.cache = {}
        if self.cache_file.exists():
            for line in self.cache_file.read_text(encoding="utf-8").splitlines():
                self.cache.update(json.loads(line))

    def call(self, path: str, data: dict | None = None) -> dict:
        body = json.dumps(data).encode() if data else None
        request = urllib.request.Request(self.params.url + path, data=body)
        for wait in (*RETRY_WAITS, None):
            try:
                with urllib.request.urlopen(request, timeout=120) as reply:
                    return json.load(reply)
            except OSError as error:
                # Ollama restarts its model after a crash, so server errors can go away
                broken = isinstance(error, urllib.error.HTTPError) and error.code >= 500
                if not broken or wait is None:
                    raise ValueError(f"Ollama failed at {self.params.url}: {error}") from error
                print(f"Ollama error, trying again in {wait} s: {error}")
                time.sleep(wait)
        raise AssertionError("not reached")

    def ask(self, crop: np.ndarray) -> dict[str, str] | None:
        """Return one answer per question, or None if the reply cannot be used."""
        height = self.params.crop_height
        width = max(32, round(crop.shape[1] * height / crop.shape[0]))
        file = io.BytesIO()
        Image.fromarray(crop).resize((width, height), Image.Resampling.BICUBIC).save(file, "PNG")
        key = [self.digest, PROMPT, SCHEMA, self.seed, hashlib.sha256(file.getvalue()).hexdigest()]
        key = hashlib.sha256(json.dumps(key).encode()).hexdigest()
        if key not in self.cache:
            self.cache[key] = self.request(file.getvalue())
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_file.open("a", encoding="utf-8") as out:
                out.write(json.dumps({key: self.cache[key]}) + "\n")
        return self.cache[key]

    def request(self, png: bytes) -> dict[str, str] | None:
        reply = self.call(
            "/api/chat",
            {
                "model": self.params.model,
                "messages": [
                    {
                        "role": "user",
                        "content": PROMPT,
                        "images": [base64.b64encode(png).decode()],
                    }
                ],
                "format": SCHEMA,
                "stream": False,
                "options": {
                    "temperature": 0,
                    "seed": self.seed,
                    "num_predict": 200,
                    "num_ctx": 2048,
                },
            },
        )
        try:
            answer = json.loads(reply["message"]["content"])
            if all(answer[k] in (*v, UNCLEAR) for k, v in QUESTIONS.items()):
                return answer
        except (ValueError, KeyError, TypeError):
            pass
        return None

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        raise NotImplementedError("this probe reads answers, not pixels")

    def pick(self, source: VideoSource) -> dict[tuple[str, int], tuple[int, np.ndarray]]:
        """Biggest crop of each person in each camera, with its position in the video."""
        best: dict[tuple[str, int], tuple[int, np.ndarray]] = {}
        for i, (crop, person, camera) in enumerate(labelled_crops(source, self.params.min_height)):
            if (camera, person) not in best or crop.size > best[camera, person][1].size:
                best[camera, person] = (i, crop.copy())
        return best

    def to_crops(self, keys: list[tuple[str, int]], answers: list[dict | None]) -> Crops:
        sizes = [len(v) for v in QUESTIONS.values()]
        starts = np.cumsum([0, *sizes])
        features = np.zeros((len(keys), starts[-1]), dtype=np.float32)
        for row, answer in zip(features, answers, strict=True):
            for (start, _), (question, options) in zip(
                pairwise(starts), QUESTIONS.items(), strict=True
            ):
                if answer and answer[question] != UNCLEAR:
                    row[start + options.index(answer[question])] = 1
        features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1)
        return Crops(features, np.array([k[1] for k in keys]), np.array([k[0] for k in keys]))

    def evaluate(self, raw: VideoSource, anon: VideoSource) -> list[Metric]:
        raw_best, anon_best = self.pick(raw), self.pick(anon)
        keys = sorted(raw_best)
        if [raw_best[k][0] for k in keys] != [anon_best[k][0] for k in keys]:
            raise ValueError("raw and anonymized video do not have the same people")
        raw_answers = [self.ask(raw_best[k][1]) for k in keys]
        anon_answers = [self.ask(anon_best[k][1]) for k in keys]

        # the model would keep 3 GB of GPU memory for 5 minutes
        self.call("/api/generate", {"model": self.params.model, "keep_alive": 0})

        used = [(a, b) for a, b in zip(raw_answers, anon_answers, strict=True) if a and b]
        if not used:
            raise ValueError("the model gave no usable answers")
        per_question = {}
        for question in QUESTIONS:
            # a question only counts if the model could answer it on the original crop
            pairs = [(a[question], b[question]) for a, b in used if a[question] != UNCLEAR]
            if pairs:
                first, second = map(np.array, zip(*pairs, strict=True))
                per_question[question] = kappa(first, second)
        reference = self.to_crops(keys, raw_answers)
        metrics = self.compare(reference, reference, self.to_crops(keys, anon_answers))
        replies = [a is not None for a in raw_answers + anon_answers]
        extra = {
            "kappa_mean": float(np.mean(list(per_question.values()))),
            **{f"kappa_{k}": v for k, v in per_question.items()},
        }
        metrics += [
            Metric(
                name=f"{self.cfg.name}.{k}",
                status="ok",
                value=v,
                n=len(used),
                higher_is_better=False,
            )
            for k, v in extra.items()
        ]
        metrics.append(
            Metric(
                name=f"{self.cfg.name}.reply_rate",
                status="ok",
                value=float(np.mean(replies)),
                n=len(replies),
                higher_is_better=True,
                note=f"{self.params.model} {self.digest}",
            )
        )
        return metrics
