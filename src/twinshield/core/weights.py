from __future__ import annotations

import hashlib
import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Weights:
    file: str
    url: str
    sha256: str
    # set if the url is a zip file and only this file in it is needed
    member: str | None = None


def weights_dir() -> Path:
    default = Path.home() / ".cache" / "twinshield"
    return Path(os.environ.get("TWINSHIELD_WEIGHTS", default))


def get_weights(weights: Weights) -> Path:
    """Download once and check the hash every time."""
    path = weights_dir() / weights.file
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {weights.file}")
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(weights.url, part)
        if weights.member:
            with zipfile.ZipFile(part) as archive:
                data = archive.read(weights.member)
            part.write_bytes(data)
        part.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != weights.sha256:
        raise ValueError(f"{path} does not match the expected hash, delete it and try again")
    return path


def load_onnx(weights: Weights):
    try:
        import onnxruntime
    except ImportError as error:
        raise ValueError('this needs onnxruntime, run: pip install -e ".[models]"') from error
    # uses the GPU only if onnxruntime-gpu is installed
    wanted = ("CUDAExecutionProvider", "CPUExecutionProvider")
    providers = [p for p in wanted if p in onnxruntime.get_available_providers()]
    options = onnxruntime.SessionOptions()
    # leave room for other runs started at the same time
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    # OSNet has many tiny weights that are very slow on CPU, this does not change its output
    options.add_session_config_entry("session.set_denormal_as_zero", "1")
    return onnxruntime.InferenceSession(str(get_weights(weights)), options, providers=providers)
