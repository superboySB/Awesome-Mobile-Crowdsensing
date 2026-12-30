"""Record actual browser states from a verified offline replay, without interpolation."""

import hashlib
import io
import json
import math
import subprocess
from pathlib import Path

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

SOURCE = Path("/input")
DEST = Path("/output")
MAX_FRAMES = 181
VIEW = {"width": 1280, "height": 900}


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def sample(lo, hi):
    """Keep boundaries, including the initial position if the trace has one."""
    if hi <= lo:
        raise ValueError("The clock does not advance")
    n = min(hi - lo + 1, MAX_FRAMES)
    return [lo + round((hi - lo) * i / (n - 1)) for i in range(n)]


def encode(path, fps):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(fps),
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-i",
            "pipe:0",
            "-an",
            "-vcodec",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def record(browser, trace):
    page = browser.new_page(viewport=VIEW, device_scale_factor=1, locale="zh-CN", offline=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto((SOURCE / "replay.html").as_uri())
    page.evaluate("document.fonts.ready")
    if errors:
        raise RuntimeError(errors)
    slider = page.locator("input[type=range]").first
    slider.wait_for(timeout=5000)
    lo, hi = slider.evaluate("el=>[Number(el.min || 0),Number(el.max || 100)]")
    if hi - lo not in (len(trace["frames"]), len(trace["frames"]) - 1):
        raise ValueError(f"Clock {lo}..{hi} and {len(trace['frames'])} samples disagree")
    ticks = sample(lo, hi)
    fps = max(1, math.ceil(len(ticks) / 18))
    first = None
    max_change = 0
    poster = len(ticks) * 2 // 3
    hashes = set()
    path = DEST / "replay.mp4"
    with encode(path, fps) as encoder:
        for ix, tick in enumerate(ticks):
            slider.evaluate(
                """(el,tick)=>{
                    el.value=String(tick)
                    el.dispatchEvent(new Event('input',{bubbles:true}))
                    if (Number(el.value)!==tick) throw Error("clock rejected input")
                }""",
                tick,
            )
            page.evaluate("new Promise(resolve=>requestAnimationFrame(()=>resolve(true)))")
            if errors:
                raise RuntimeError(errors)
            shot = page.screenshot(animations="disabled")
            hashes.add(hashlib.sha256(shot).digest())
            encoder.stdin.write(shot)
            if ix in (0, len(ticks) // 2, poster, len(ticks) - 1):
                frame = Image.open(io.BytesIO(shot)).convert("RGB")
                if ix == 0:
                    first = frame
                if ix == poster:
                    frame.save(DEST / "poster.jpg", quality=91, subsampling=0)
                histogram = ImageChops.difference(frame, first).convert("L").histogram()
                max_change = max(max_change, sum(histogram[16:]))
    if encoder.returncode or len(hashes) < 2 or max_change < 500:
        raise ValueError(f"Invalid video, code {encoder.returncode}, changed pixels {max_change}")
    stream = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", path]
        )
    )["streams"][0]
    if int(stream["nb_frames"]) != len(ticks) or stream["codec_name"] != "h264":
        raise ValueError("Unexpected encoded video")
    return {
        "branch": trace["branch"],
        "algorithm": trace["algorithm"],
        "checkpoint_sha256": trace["sha256"],
        "trace_sha256": digest(SOURCE / "trace.json"),
        "html_sha256": digest(SOURCE / "replay.html"),
        "video_sha256": digest(path),
        "poster_sha256": digest(DEST / "poster.jpg"),
        "poster_tick": ticks[poster],
        "ticks": ticks,
        "fps": fps,
        "unique_screens": len(hashes),
        "viewport": VIEW,
        "chromium": browser.version,
    }


def main():
    trace = json.loads((SOURCE / "trace.json").read_text())
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/usr/bin/chromium", args=["--disable-gpu", "--disable-background-networking"]
        )
        info = record(browser, trace)
        browser.close()
    (DEST / "recording.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    print(info["branch"], info["unique_screens"], "unique frames", info["video_sha256"])


if __name__ == "__main__":
    main()
