from __future__ import annotations

import numpy as np
from PIL import Image

from twinshield.core.config import ProbeConfig
from twinshield.core.registry import register
from twinshield.core.weights import Weights, load_onnx
from twinshield.probes.reid import ReidProbe

OSNET = Weights(
    file="osnet_x0_25_msmt17.onnx",
    url="https://huggingface.co/anriha/osnet_x0_25_msmt17/resolve/"
    "1e22b925c70caa5591e9fab3f5540af8484bcad8/osnet_x0_25_msmt17.onnx",
    sha256="e78604f4ccda49b8f41cd0f8f7303800ce75d2361895ebb0729513c1bf53d277",
)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@register("probe", "osnet")
class OsnetProbe(ReidProbe):
    """Neural attacker: OSNet x0.25 trained for person re-identification on MSMT17."""

    def __init__(self, cfg: ProbeConfig, seed: int) -> None:
        super().__init__(cfg, seed)
        self.session = load_onnx(OSNET)
        self.input = self.session.get_inputs()[0].name

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        # the model file only accepts full batches, unused rows stay zero
        batch = np.zeros((self.batch_size, 3, 256, 128), dtype=np.float32)
        for i, crop in enumerate(crops):
            image = Image.fromarray(crop).resize((128, 256), Image.Resampling.BILINEAR)
            pixels = (np.asarray(image, dtype=np.float32) / 255 - MEAN) / STD
            batch[i] = pixels.transpose(2, 0, 1)
        features = self.session.run(None, {self.input: batch})[0][: len(crops)]
        return features / np.linalg.norm(features, axis=1, keepdims=True)
