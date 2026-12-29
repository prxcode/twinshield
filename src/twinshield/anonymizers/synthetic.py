from __future__ import annotations

import gc
import hashlib
from dataclasses import replace
from importlib.util import find_spec

import numpy as np
import torch
from PIL import Image, ImageFilter
from pydantic import Field
from scipy.ndimage import distance_transform_edt, gaussian_filter

from twinshield.anonymizers.pose import PoseFinder, draw_body, draw_pose, usable
from twinshield.anonymizers.redact import RedactParams
from twinshield.core.config import AnonymizerConfig
from twinshield.core.crops import box_slice, corners
from twinshield.core.interfaces import Anonymizer, VideoSource
from twinshield.core.people import PeopleFinder
from twinshield.core.types import Clip, PersonBox
from twinshield.core.weights import weights_dir
from twinshield.core.yolox import iou

# names and versions of the models on Hugging Face
INPAINT = (
    "stable-diffusion-v1-5/stable-diffusion-inpainting",
    "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb",
)
CONTROL = ("lllyasviel/control_v11p_sd15_openpose", "9ae9f970358db89e211b87c915f9535c6686d5ba")
LCM = ("latent-consistency/lcm-lora-sdv1-5", "cf2fced511dbe7e26c8d1d397e728fbab875db4b")

TINY_VAE = ("madebyollin/taesd", "614f76814bbe30edbe2e627ace1c2234c81a2c0e")

PACKAGES = ("diffusers", "transformers", "accelerate", "peft")

# the generator breaks down on smaller images
WIDTH, HEIGHT = 256, 512
COLORS = "black white gray red orange yellow green blue purple pink brown beige".split()
TOPS = ["coat", "jacket", "sweater", "shirt", "hoodie"]
BOTTOMS = ["trousers", "jeans", "shorts", "skirt"]
HAIR = ["short dark hair", "long dark hair", "short blond hair", "long blond hair", "gray hair"]


class SyntheticParams(RedactParams):
    pad: float = Field(default=0.1, ge=0)
    steps: int = Field(default=4, ge=1)
    pose_strength: float = Field(default=1.0, ge=0)
    batch: int = Field(default=8, ge=1)


def clothes(seed: int) -> str:
    """Random clothes that have nothing to do with the real person."""
    rng = np.random.default_rng(seed)
    top, bottom, hair = (str(rng.choice(x)) for x in (TOPS, BOTTOMS, HAIR))
    first, second = (str(c) for c in rng.choice(COLORS, 2))
    return (
        f"photo of one person with {hair} wearing a {first} {top} and {second} {bottom}, "
        "full body, outdoors, daylight, surveillance camera"
    )


def number(*parts) -> int:
    text = " ".join(map(str, parts))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:6], "big")


def empty_background(images: list[np.ndarray], hidden: list[list[tuple]]) -> np.ndarray:
    """Median of all frames, using only pixels where nobody was found."""
    out = np.empty(images[0].shape, dtype=np.float32)
    masks = np.zeros((len(images), *images[0].shape[:2]), dtype=bool)
    for mask, areas in zip(masks, hidden, strict=True):
        for x1, y1, x2, y2 in areas:
            mask[y1:y2, x1:x2] = True
    # in strips, because all frames at once need too much memory
    for top in range(0, len(out), 60):
        strip = torch.from_numpy(np.stack([i[top : top + 60] for i in images])).float()
        strip[torch.from_numpy(masks[:, top : top + 60])] = torch.nan
        out[top : top + 60] = strip.nanmedian(dim=0).values.numpy()
    empty = np.isnan(out[..., 0])
    if empty.all():
        raise ValueError("people cover the whole image in every frame")
    if empty.any():
        # someone always stood here, so copy the closest pixel that was free once
        rows, cols = distance_transform_edt(empty, return_distances=False, return_indices=True)
        out = out[rows, cols]
    return out.round().astype(np.uint8)


def match_light(plate: np.ndarray, image: np.ndarray, areas: list[tuple]) -> np.ndarray:
    """Make the empty background as bright as this frame, using only pixels outside the areas."""
    free = np.ones(image.shape[:2], dtype=np.float32)
    for x1, y1, x2, y2 in areas:
        free[y1:y2, x1:x2] = 0
    height, width = free.shape
    small = (max(1, width // 40), max(1, height // 40))

    def shrink(layer: np.ndarray) -> np.ndarray:
        reduced = Image.fromarray(layer.astype(np.float32)).resize(small, Image.Resampling.BOX)
        return gaussian_filter(np.asarray(reduced), 3)

    gain = np.empty(image.shape, dtype=np.float32)
    for c in range(3):
        # the small constant keeps places without free pixels close to 1
        ratio = (shrink(image[..., c] * free) + 0.5) / (shrink(plate[..., c] * free) + 0.5)
        big = Image.fromarray(ratio).resize((width, height), Image.Resampling.BILINEAR)
        gain[..., c] = np.asarray(big)
    return (plate * gain.clip(0.5, 2)).round().clip(0, 255).astype(np.uint8)


class Synthetic(Anonymizer):
    """Replaces people with generated ones in the same pose.

    The generator only gets the empty background and the pose, never pixels of the real person.
    """

    def __init__(self, cfg: AnonymizerConfig, seed: int) -> None:
        super().__init__(cfg, seed)
        # the models are loaded late, so say now if something is missing
        missing = [p for p in PACKAGES if find_spec(p) is None]
        if missing:
            raise ValueError(
                f'synthetic needs {", ".join(missing)}, run: pip install -e ".[synthetic]"'
            )
        self.params = SyntheticParams(**cfg.params)
        self.finder = PeopleFinder() if self.params.boxes == "detected" else None
        self.pose = PoseFinder()
        self.background: dict[str, np.ndarray] = {}
        self.pipe = None

    def load(self):
        from diffusers import (
            AutoencoderTiny,
            ControlNetModel,
            LCMScheduler,
            StableDiffusionControlNetInpaintPipeline,
        )

        kind = torch.float16 if torch.cuda.is_available() else torch.float32
        where = {"torch_dtype": kind, "variant": "fp16", "cache_dir": weights_dir() / "hub"}
        control = ControlNetModel.from_pretrained(CONTROL[0], revision=CONTROL[1], **where)
        pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
            INPAINT[0], revision=INPAINT[1], controlnet=control, safety_checker=None,
            feature_extractor=None, requires_safety_checker=False, **where,
        )  # fmt: skip
        # much less memory than the normal decoder and looks the same at this size
        pipe.vae = AutoencoderTiny.from_pretrained(
            TINY_VAE[0], revision=TINY_VAE[1], torch_dtype=kind, cache_dir=where["cache_dir"]
        )
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        # without the file name this fails when there is no internet
        pipe.load_lora_weights(
            LCM[0], revision=LCM[1], weight_name="pytorch_lora_weights.safetensors",
            cache_dir=where["cache_dir"],
        )  # fmt: skip
        pipe.fuse_lora()
        pipe.set_progress_bar_config(disable=True)
        return pipe.to("cuda" if torch.cuda.is_available() else "cpu")

    def close(self) -> None:
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def find(self, image: np.ndarray, boxes: list[PersonBox]) -> np.ndarray:
        if self.finder:
            return self.finder.find(image)
        return np.array([b.xyxy for b in boxes], dtype=float).reshape(-1, 4)

    def areas(self, found: np.ndarray, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        size = image.shape[:2]
        return [
            corners(box_slice(PersonBox(tuple(b), track_id=-1), *size, pad=self.params.pad))
            for b in found
        ]

    def prepare(self, source: VideoSource) -> None:
        self.background = {}
        for camera in source.cameras:
            images, hidden = [], []
            for clip in source.clips(camera):
                for image, boxes in zip(clip.images, clip.boxes, strict=True):
                    images.append(image)
                    hidden.append(self.areas(self.find(image, boxes), image))
            self.background[camera] = empty_background(images, hidden)

    def identities(self, camera: str, frame: int, found: np.ndarray, boxes: list[PersonBox]):
        """One number per found person. People with the same number get the same new look."""
        names = [("new", camera, frame, i) for i in range(len(found))]
        if self.cfg.scope != "frame" and len(found) and boxes:
            overlap = iou(found, np.array([b.xyxy for b in boxes], dtype=float))
            for i, j in enumerate(overlap.argmax(axis=1)):
                # track numbers come from the dataset, someone it does not know is new each time
                if overlap[i, j] >= 0.3:
                    track = ("track", camera, boxes[j].track_id)
                    person = ("person", boxes[j].person_id)
                    names[i] = person if self.cfg.scope == "session" else track
        return [number(self.seed, *name) for name in names]

    def anonymize(self, clip: Clip) -> Clip:
        images = clip.images.copy()
        hidden = []
        for image, frame, boxes in zip(images, clip.frame_ids, clip.boxes, strict=True):
            found = self.find(image, boxes)
            # far people first, so that near ones cover them
            found = found[np.argsort(found[:, 3], kind="stable")]
            joints = [self.pose.find(image, box) for box in found]
            areas = self.areas(found, image)
            plate = match_light(self.background[clip.camera_id], image, areas)
            for x1, y1, x2, y2 in areas:
                image[y1:y2, x1:x2] = plate[y1:y2, x1:x2]
            names = self.identities(clip.camera_id, frame, found, boxes)
            self.draw(image, plate, found, areas, joints, names)
            hidden.append(areas)
        return replace(clip, images=images, meta={**clip.meta, "hidden": hidden})

    def draw(self, image, plate, found, areas, joints, names) -> None:
        views, poses, bodies = [], [], []
        for box, points in zip(found, joints, strict=True):
            height = max(1.2 * (box[3] - box[1]), 2.4 * (box[2] - box[0]), 16)
            scale = height / HEIGHT
            left, top = (box[0] + box[2] - WIDTH * scale) / 2, (box[1] + box[3] - height) / 2
            views.append((scale, left, top))
            points = points.copy()
            points[:, :2] = (points[:, :2] - [left, top]) / scale
            poses.append(draw_pose(points, (WIDTH, HEIGHT)))
            bodies.append(draw_body(points, (WIDTH, HEIGHT), (box[3] - box[1]) / scale))
        base = Image.fromarray(plate)
        crops = [
            base.transform(
                (WIDTH, HEIGHT), Image.Transform.AFFINE, (s, 0, x, 0, s, y),
                Image.Resampling.BICUBIC,
            )
            for s, x, y in views
        ]  # fmt: skip
        # people without a usable pose are only removed
        todo = [i for i, points in enumerate(joints) if usable(points)]
        people = {}
        for start in range(0, len(todo), self.params.batch):
            part = todo[start : start + self.params.batch]
            made = self.generate(*([x[i] for i in part] for x in (crops, bodies, poses, names)))
            people.update(zip(part, made, strict=True))
        for i in todo:
            self.paste(image, areas[i], views[i], people[i], bodies[i])

    def generate(self, crops, bodies, poses, names) -> list[Image.Image]:
        if self.pipe is None:
            self.pipe = self.load()
        return self.pipe(
            prompt=[clothes(n) for n in names],
            image=crops, mask_image=bodies, control_image=poses,
            generator=[torch.Generator().manual_seed(n) for n in names],
            width=WIDTH, height=HEIGHT, strength=1.0,
            num_inference_steps=self.params.steps,
            guidance_scale=1.0,
            controlnet_conditioning_scale=self.params.pose_strength,
        ).images  # fmt: skip

    def paste(self, image, area, view, person: Image.Image, body: Image.Image) -> None:
        x1, y1, x2, y2 = area
        scale, left, top = view
        if x2 <= x1 or y2 <= y1:
            return
        # shrink first, reading single pixels from a big picture gives jagged edges
        size = (max(1, round(WIDTH * scale)), max(1, round(HEIGHT * scale)))
        small = person.resize(size, Image.Resampling.LANCZOS)
        mask = body.filter(ImageFilter.GaussianBlur(3)).resize(size, Image.Resampling.BILINEAR)
        move = (1, 0, x1 - left, 0, 1, y1 - top)
        shape = (x2 - x1, y2 - y1)
        kind = (shape, Image.Transform.AFFINE, move, Image.Resampling.BILINEAR)
        color = np.asarray(small.transform(*kind), dtype=np.float32)
        alpha = np.asarray(mask.transform(*kind), dtype=np.float32)[..., None] / 255
        old = image[y1:y2, x1:x2]
        image[y1:y2, x1:x2] = (alpha * color + (1 - alpha) * old).round().astype(np.uint8)
