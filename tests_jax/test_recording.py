"""A changed title, timestamp or video container must not hide a reused rollout."""

import json
from pathlib import Path

import pytest
from PIL import Image

from mcs.recording import check_distinct, inspect, sha256


def saved(path: Path, task):
    out = path / "showcase"
    out.mkdir(parents=True)
    (path / "README.md").write_text("See [video](showcase/replay.mp4)")
    (path / "actor").write_text(task)
    data = {
        "branch": task,
        "checkpoint": "actor",
        "sha256": sha256(path / "actor"),
        "seed": 2,
        "algorithm": task,
        "frames": [{"t": 0, "action": 2}, {"t": 1, "action": 4}],
    }
    (out / "trace.json").write_text(json.dumps(data))
    recording = {
        "branch": task,
        "algorithm": task,
        "checkpoint_sha256": data["sha256"],
        "ticks": [0, 1],
        "unique_screens": 2,
        "poster_tick": 1,
        "gif_frames": 2,
        "gif_delay_ms": 150,
        "gif_last_tick": 1,
        "trace_sha256": sha256(out / "trace.json"),
    }
    for tag, filename in (("html", "replay.html"), ("poster", "poster.jpg"), ("video", "replay.mp4")):
        f = out / filename
        f.write_text(task + filename)
        recording[tag + "_sha256"] = sha256(f)
    gif = out / "replay.gif"
    frames = [Image.new("RGB", (4, 3), color) for color in ("navy", "orange")]
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=150, loop=0, comment=task)
    recording["gif_sha256"] = sha256(gif)
    (out / "recording.json").write_text(json.dumps(recording))
    return inspect(path, task)


def test_matching_trajectory_detected_even_with_different_weights_and_rendering(tmp_path):
    a, b = [saved(tmp_path / task, task) for task in ("jax-test", "jax-other")]
    with pytest.raises(ValueError, match="frames_sha256 repeated"):
        check_distinct([a, b])
    b["frames_sha256"] = "different"
    check_distinct([a, b])
    for name in ("checkpoint", "html", "video", "gif", "poster"):
        key = name + "_sha256"
        with pytest.raises(ValueError, match=key):
            check_distinct([a, {**b, key: a[key]}])


def test_recording_rejects_mismatched_task_checkpoint_and_reproduction(tmp_path):
    saved(tmp_path, "jax-test")
    with pytest.raises(ValueError, match="Wrong task"):
        inspect(tmp_path, "jax-wrong")
    (tmp_path / "trace.json").write_text("[]")
    with pytest.raises(ValueError, match="Independently replayed"):
        inspect(tmp_path, "jax-test", tmp_path)
    (tmp_path / "actor").write_text("other")
    with pytest.raises(ValueError, match="Wrong model"):
        inspect(tmp_path, "jax-test")


def test_missing_or_replaced_preview_fails(tmp_path):
    saved(tmp_path, "jax")
    gif = tmp_path / "showcase/replay.gif"
    gif.write_bytes(b"GIF89a")
    with pytest.raises(ValueError, match="Changed preview"):
        inspect(tmp_path, "jax")
    gif.unlink()
    with pytest.raises(FileNotFoundError):
        inspect(tmp_path, "jax")


def test_matching_hash_cannot_hide_a_still_image(tmp_path):
    saved(tmp_path, "jax")
    gif = tmp_path / "showcase/replay.gif"
    Image.new("RGB", (4, 3), "navy").save(gif)
    path = gif.with_name("recording.json")
    path.write_text(json.dumps(dict(json.loads(path.read_text()), gif_sha256=sha256(gif))))
    with pytest.raises(ValueError, match="multi-frame"):
        inspect(tmp_path, "jax")
