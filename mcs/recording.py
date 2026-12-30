"""Check a recording against raw inference data, its model and a second rollout."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_preview(media, rec):
    """Bind the browser preview to the MP4's recording manifest."""
    path = media / "replay.gif"
    if rec.get("gif_sha256") != sha256(path):
        raise ValueError(f"Changed preview in {media}")
    if not (2 <= rec["gif_frames"] <= len(rec["ticks"]) and rec["gif_last_tick"] in rec["ticks"]):
        raise ValueError(f"Invalid preview time range in {media}")
    with Image.open(path) as preview:
        if preview.format != "GIF" or preview.n_frames != rec["gif_frames"] or preview.info.get("loop") != 0:
            raise ValueError(f"Expected a looping multi-frame GIF in {media}")
        hashes = set()
        for i in range(preview.n_frames):
            preview.seek(i)
            if preview.info.get("duration") != rec["gif_delay_ms"] or rec["gif_delay_ms"] <= 0:
                raise ValueError(f"Wrong frame duration in {media}")
            hashes.add(hashlib.sha256(preview.convert("RGB").tobytes()).digest())
        if len(hashes) < min(8, rec["gif_frames"]):
            raise ValueError(f"Static preview in {media}")


def inspect(root, branch, regenerated=None, *, variant=None):
    media = root / "showcase"
    if variant:
        media = media / variant
    trace = json.loads((media / "trace.json").read_text())
    rec = json.loads((media / "recording.json").read_text())
    if trace["branch"] != branch or rec["branch"] != branch or not trace["algorithm"]:
        raise ValueError(f"Wrong task: {branch}")
    if not isinstance(trace["seed"], int) or rec["algorithm"] != trace["algorithm"]:
        raise ValueError("Missing seed or conflicting algorithm")
    checkpoint = (root / trace["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(root.resolve()) or not checkpoint.is_file():
        raise ValueError(f"Unpublished checkpoint: {checkpoint}")
    if sha256(checkpoint) != trace["sha256"] or rec["checkpoint_sha256"] != trace["sha256"]:
        raise ValueError("Wrong model for this replay")
    payload = trace["frames"]
    if not isinstance(payload, list) or len(payload) < 2 or all(x == payload[0] for x in payload):
        raise ValueError("Empty or static rollout")
    for kind, filename in (
        ("trace", "trace.json"),
        ("html", "replay.html"),
        ("video", "replay.mp4"),
        ("poster", "poster.jpg"),
    ):
        if sha256(media / filename) != rec[f"{kind}_sha256"]:
            raise ValueError(f"{branch} {filename} changed since recording")
    ticks = rec["ticks"]
    if (
        len(ticks) < 2
        or sorted(set(ticks)) != ticks
        or rec["unique_screens"] < 2
        or rec["unique_screens"] > len(ticks)
        or rec["poster_tick"] not in ticks
        or ticks[-1] - ticks[0] not in (len(payload) - 1, len(payload))
    ):
        raise ValueError("Video clock does not match the rollout")
    check_preview(media, rec)
    if regenerated:
        for name in ("trace.json", "replay.html"):
            if sha256(regenerated / name) != sha256(media / name):
                raise ValueError(f"Independently replayed {branch} differs in {name}")
    if branch != "jax":
        if (root / "release/report/replay/replay.html").exists():
            raise ValueError(f"{branch} still contains the unrelated KAIST recording")
        readme = (root / "README.md").read_text()
        if "release/report/replay" in readme or "showcase/replay.mp4" not in readme:
            raise ValueError("README must point to the task recording")
    frame_digest = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return {
        "branch": branch,
        "algorithm": trace["algorithm"],
        "seed": trace["seed"],
        "frames": len(payload),
        "gif_frames": rec["gif_frames"],
        "checkpoint": trace["checkpoint"],
        "frames_sha256": frame_digest,
        **{k: v for k, v in rec.items() if k.endswith("_sha256")},
    }


def check_distinct(entries):
    for field in (
        "frames_sha256",
        "checkpoint_sha256",
        "video_sha256",
        "gif_sha256",
        "html_sha256",
        "poster_sha256",
    ):
        seen = {}
        for item in entries:
            digest = item[field]
            if digest in seen:
                raise ValueError(f"{field} repeated in {seen[digest]} and {item['branch']}")
            seen[digest] = item["branch"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch")
    parser.add_argument("--regenerated", type=Path)
    parser.add_argument("--variant", choices=("sf", "6d3c", "8d8c"))
    args = parser.parse_args()
    info = inspect(Path("."), args.branch, args.regenerated, variant=args.variant)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
