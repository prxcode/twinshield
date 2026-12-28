"""Draw the example images in the README from the fake dataset."""

import tempfile
from pathlib import Path

from PIL import Image

from twinshield.core.config import AnonymizerConfig, SourceConfig
from twinshield.core.registry import lookup
from twinshield.sources.fixture import make_fixture
from twinshield.sources.saved import SavedSource

OUT = Path(__file__).parent.parent / "docs" / "images"
CAMERA, FRAME = "cam1", 4
AREA = (60, 40, 220, 160)

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder) / "fixture"
    make_fixture(root, frames=FRAME + 1)
    source = SavedSource(SourceConfig(name="saved", root=root, split="all"))
    clip = list(source.clips(CAMERA))[FRAME]
    OUT.mkdir(exist_ok=True)
    for name in ("none", "blur", "pixelate", "solid"):
        method = lookup("anonymizer", name)(AnonymizerConfig(name=name), 0)
        image = Image.fromarray(method.anonymize(clip).images[0]).crop(AREA)
        size = (image.width * 3, image.height * 3)
        image.resize(size, Image.Resampling.NEAREST).save(OUT / f"{name}.png", optimize=True)
