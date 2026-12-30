"""Integrity and task-specific numerical checks for the time-aware-location-prediction recording."""

import json
import sys
from pathlib import Path
from xml.etree import ElementTree

from mcs.train import digest, write_json

MODEL = Path("experiments/location/calendar/best.npz")
TASK = "jax-time-aware-location-prediction"
ASSETS = ("trace.json", "preview.svg", "replay.html")


def write(out, algorithm, seed, frames, template, svg, **extra):
    payload = dict(
        branch=TASK,
        algorithm=algorithm,
        seed=seed,
        checkpoint=str(MODEL),
        sha256=digest(MODEL),
        frames=frames,
        **extra,
    )
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    if template.count("__TRACE__") != 1:
        raise ValueError("Expected exactly one trace placeholder")
    out.mkdir(parents=True, exist_ok=True)
    (out / "trace.json").write_text(text + "\n")
    (out / "replay.html").write_text(template.replace("__TRACE__", text))
    (out / "preview.svg").write_text(svg)
    write_json(out / "manifest.json", {k: digest(out / k) for k in ASSETS})


def verify(root):
    from loc.showcase import validate

    hashes = json.loads((root / "manifest.json").read_text())
    if hashes != {k: digest(root / k) for k in ASSETS}:
        raise ValueError("Recording file digest mismatch")
    raw = (root / "trace.json").read_text().strip()
    data = json.loads(raw)
    if (
        data["branch"] != TASK
        or data["checkpoint"] != str(MODEL)
        or data["sha256"] != digest(MODEL)
        or not data["algorithm"]
        or not isinstance(data["seed"], int)
        or len(data["frames"]) < 2
    ):
        raise ValueError("Recording does not match the released task or weights")
    if raw not in (root / "replay.html").read_text():
        raise ValueError("Embedded data and trace differ")
    ElementTree.parse(root / "preview.svg")
    validate(data)
    print(f"Verified {TASK}, {len(data['frames'])} frames, {data['sha256']}")


if __name__ == "__main__":
    verify(Path(sys.argv[1] if len(sys.argv) > 1 else "showcase"))
