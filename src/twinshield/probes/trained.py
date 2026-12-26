from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image
from pydantic import Field
from torch import nn
from torch.nn import functional as F

from twinshield.core.config import ProbeConfig
from twinshield.core.interfaces import VideoSource
from twinshield.core.types import Metric
from twinshield.core.weights import Weights, get_weights
from twinshield.probes.osnet import MEAN, STD
from twinshield.probes.osnet_model import OSNet, load_osnet
from twinshield.probes.reid import Crops, ReidParams, ReidProbe, labelled_crops, rank

OSNET_X1 = Weights(
    file="osnet_x1_0_msmt17.pth",
    url="https://huggingface.co/kaiyangzhou/osnet/resolve/a5c5cc037c24235cda3b21085b93ad77c9616224/"
    "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10"
    "_softmax_labelsmooth_flip_jitter.pth",
    sha256="48df972f72887b95cf3b43b3a07c3a7d2398381aea0f9cae64a7ef11d512b727",
)


class TrainedParams(ReidParams):
    # fixed before looking at any test result
    steps: int = Field(default=2000, ge=1)
    people_per_batch: int = Field(default=16, ge=2)
    crops_per_person: int = Field(default=4, ge=2)
    learning_rate: float = Field(default=3e-4, gt=0)
    margin: float = Field(default=0.3, gt=0)


def triplet_loss(features: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    """For each crop, compare its least similar match with its most similar stranger."""
    distance = 1 - features @ features.T
    same = labels[:, None] == labels[None]
    farthest_match = distance.masked_fill(~same, -1).amax(dim=1)
    nearest_stranger = distance.masked_fill(same, 3).amin(dim=1)
    return F.relu(farthest_match - nearest_stranger + margin).mean()


def small_crops(source: VideoSource, min_height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    images, people, cameras = [], [], []
    for crop, person, camera in labelled_crops(source, min_height):
        image = Image.fromarray(crop).resize((128, 256), Image.Resampling.BILINEAR)
        images.append(np.asarray(image))
        people.append(person)
        cameras.append(camera)
    if not images:
        raise ValueError("no labelled person crops found")
    return np.stack(images), np.array(people), np.array(cameras)


class TrainedOsnet(ReidProbe):
    """OSNet x1.0 trained on people seen both in original and in anonymized video."""

    Params = TrainedParams

    def __init__(self, cfg: ProbeConfig, seed: int) -> None:
        super().__init__(cfg, seed)
        if cfg.attacker != "adaptive":
            raise ValueError("trained_osnet needs attacker: adaptive")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        self.frozen = self.new_model().eval()
        self.model: OSNet | None = None
        self.seen: set[int] = set()

    def new_model(self) -> OSNet:
        return load_osnet(get_weights(OSNET_X1)).to(self.device)

    def to_input(self, images: np.ndarray) -> torch.Tensor:
        batch = torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2)
        # without contiguous() training is about 5 times slower
        batch = batch.contiguous().float() / 255
        return (batch - self.mean) / self.std

    def fit(self, raw: VideoSource, anon: VideoSource) -> None:
        sets = [small_crops(source, self.params.min_height) for source in (raw, anon)]
        images = np.concatenate([s[0] for s in sets])
        ids, labels = np.unique(np.concatenate([s[1] for s in sets]), return_inverse=True)
        hidden = np.repeat([False, True], [len(s[0]) for s in sets])
        self.seen = set(ids.tolist())
        # half of each person's crops are original and half are anonymized
        groups = [
            [np.flatnonzero((labels == i) & (hidden == h)) for h in (0, 1)] for i in range(len(ids))
        ]
        usable = [i for i, pair in enumerate(groups) if all(map(len, pair))]
        self.model = self.train(images, labels, groups, usable, len(ids))

    def train(self, images, labels, groups, usable: Sequence[int], classes: int) -> OSNet:
        p = self.params
        torch.manual_seed(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        rng = np.random.default_rng(self.seed)
        model = self.new_model().train()
        head = nn.Linear(512, classes).to(self.device)
        weights = [*model.parameters(), *head.parameters()]
        optimizer = torch.optim.AdamW(weights, lr=p.learning_rate, weight_decay=5e-4)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, p.learning_rate, total_steps=p.steps, pct_start=0.1
        )
        use_amp = self.device == "cuda"
        scaler = torch.amp.GradScaler(self.device, enabled=use_amp)
        half = p.crops_per_person // 2
        for _ in range(p.steps):
            people = rng.choice(usable, min(p.people_per_batch, len(usable)), replace=False)
            picked = np.concatenate(
                [rng.choice(groups[i][h], half, replace=True) for i in people for h in (0, 1)]
            )
            batch = images[picked]
            flip = rng.random(len(batch)) < 0.5
            batch[flip] = batch[flip, :, ::-1]
            target = torch.from_numpy(labels[picked]).to(self.device)
            with torch.autocast(self.device, enabled=use_amp):
                features = model(self.to_input(batch))
                guess = head(features)
            features = F.normalize(features.float())
            loss = F.cross_entropy(guess.float(), target, label_smoothing=0.1)
            loss = loss + triplet_loss(features, target, p.margin)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # the scaler skips a step when the numbers get too big
            if scaler.get_scale() >= before:
                schedule.step()
        return model.eval()

    @torch.inference_mode()
    def features(self, model: OSNet, images: np.ndarray) -> np.ndarray:
        parts = [model(self.to_input(images[i : i + 64])) for i in range(0, len(images), 64)]
        return F.normalize(torch.cat(parts)).cpu().numpy()

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        raise NotImplementedError("this probe works on whole sets of crops")

    def evaluate(self, raw: VideoSource, anon: VideoSource) -> list[Metric]:
        if self.model is None:
            raise ValueError("call fit before evaluate")
        sets = []
        for source in (raw, anon):
            images, people, cameras = small_crops(source, self.params.min_height)
            # only test on people the attacker has never seen
            new = ~np.isin(people, list(self.seen))
            if not new.any():
                raise ValueError("every test person was also in the training part")
            sets.append((images[new], people[new], cameras[new]))

        def crops(model: OSNet, part) -> Crops:
            return Crops(self.features(model, part[0]), part[1], part[2])

        reference = crops(self.frozen, sets[0])
        untrained = rank(crops(self.frozen, sets[1]), reference, self.seed)
        gallery, query = (crops(self.model, part) for part in sets)
        if self.device == "cuda":
            # PyTorch keeps unused GPU memory, and the vlm attack needs it
            torch.cuda.empty_cache()
        return self.compare(reference, gallery, query, {"map_anon_untrained": untrained})
