"""Fetch joanfox's Apache-2.0 Happy Hop ONNX for simulation only."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

REVISION = "c0447da668255436eea070e862ad8eb89bad2ba1"
URL = f"https://huggingface.co/joanfox/microduck-happy-hop/resolve/{REVISION}/policy.onnx"
SHA256 = "abd6db1bca2f2a583508cfd9a6fd144a7cce65b302827b9b9a0c5227fc2acae9"
SIZE = 793778
DEFAULT = Path(__file__).resolve().parents[1] / "policies" / "happy_hop.onnx"


def verify(path: Path) -> None:
    path = Path(path)
    if path.stat().st_size != SIZE or hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{path} does not match the pinned Happy Hop policy")


def fetch(path: Path = DEFAULT) -> Path:
    path = Path(path)
    if path.exists():
        verify(path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / "policy.onnx"
        with urlopen(URL, timeout=60) as response:
            tmp.write_bytes(response.read(SIZE + 1))
        verify(tmp)
        path.hardlink_to(tmp)  # Publish verified bytes without overwriting another file.
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?", default=DEFAULT)
    print("Verified", fetch(parser.parse_args().destination))
