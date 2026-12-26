"""Download some WILDTRACK frames without the full 7 GB zip. Run it again to resume."""

from __future__ import annotations

import argparse
import io
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

URL = (
    "https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip"
)


def fetch(start: int, end: int, part: Path | None = None) -> bytes:
    """Read bytes start to end (not included). Keeps partial data when the connection drops."""
    data = part.read_bytes() if part and part.exists() else b""
    for wait in (1, 2, 5, 10, 20, 30, 30, 30):
        if len(data) >= end - start:
            break
        headers = {"Range": f"bytes={start + len(data)}-{end - 1}"}
        try:
            with urllib.request.urlopen(
                urllib.request.Request(URL, headers=headers), timeout=30
            ) as r:
                if r.status != 206:
                    raise OSError("server ignored the range request")
                while chunk := r.read(65536):
                    data += chunk
        except OSError:
            time.sleep(wait)
        if part:
            part.write_bytes(data)
    if len(data) != end - start:
        raise OSError("download did not finish, run the script again")
    return data


class RemoteFile(io.RawIOBase):
    """Lets zipfile read the file list at the end of the remote zip."""

    def __init__(self) -> None:
        request = urllib.request.Request(URL, method="HEAD")
        with urllib.request.urlopen(request, timeout=30) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.size if n < 0 else min(self.size, self.pos + n)
        data = fetch(self.pos, end) if end > self.pos else b""
        self.pos = end
        return data


def list_files() -> list[zipfile.ZipInfo]:
    """The zip is over 4 GB but stores 32 bit positions, so add back what was cut off."""
    files = zipfile.ZipFile(RemoteFile()).infolist()
    base = last = 0
    for info in files:
        short = info.header_offset % 2**32
        if short < last:
            base += 2**32
        info.header_offset, last = base + short, short
    return [f for f in files if not f.filename.startswith("__MACOSX")]


def save(info: zipfile.ZipInfo, out: Path) -> None:
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    head = fetch(info.header_offset, info.header_offset + 30)
    if head[:4] != b"PK\x03\x04":
        raise OSError(f"{info.filename} is not where the zip says it is")
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    part = out.with_suffix(".part")
    data = fetch(start, start + info.compress_size, part)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    if zlib.crc32(data) != info.CRC:
        part.unlink()
        raise OSError(f"{info.filename} is damaged, run the script again")
    out.write_bytes(data)
    part.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=int, default=20, help="how many frames")
    parser.add_argument("--part", choices=["train", "test"], default="test")
    parser.add_argument("--dense", action="store_true", help="take frames in a row, for tracking")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    files = list_files()
    labels = sorted(
        (f for f in files if PurePosixPath(f.filename).match("annotations_positions/*.json")),
        key=lambda f: f.filename,
    )
    # same parts as WildtrackSource: first 60% is train, last 30% is test
    a, b = len(labels) * 6 // 10, len(labels) * 7 // 10
    part = labels[:a] if args.part == "train" else labels[b:]
    step = 1 if args.dense else max(1, len(part) // args.frames)
    chosen = part[::step][: args.frames]
    print(f"{len(labels)} labelled frames in the zip, taking {len(chosen)}", flush=True)
    for f in files:
        if "calibrations/" in f.filename and f.filename.endswith(".xml"):
            save(f, args.out / f.filename.split("/", 1)[1])
    folder = args.out / "Image_subsets"
    # every second frame first, so a stopped download is still spread over time
    for label in chosen[::2] + chosen[1::2]:
        stem = Path(label.filename).stem
        images = [
            f for f in files if PurePosixPath(f.filename).match(f"Image_subsets/*/{stem}.png")
        ]
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = [
                pool.submit(save, f, folder / Path(f.filename).parent.name / f"{stem}.png")
                for f in images
            ]
            for job in jobs:
                job.result()
        # labels come last, so the loader only sees frames that have all images
        save(label, args.out / "annotations_positions" / f"{stem}.json")
        size = sum(f.compress_size for f in images) / 1e6
        print(f"{stem}: {len(images)} cameras, {size:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
