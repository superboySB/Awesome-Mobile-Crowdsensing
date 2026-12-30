"""Record actual browser states from a verified offline replay, without interpolation."""

import hashlib
import io
import json
import math
import subprocess
import sys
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


def record(browser, trace=None):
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
    if trace is None:
        # Archived paired reports store the rollout in the HTML itself.
        report = json.loads((SOURCE / "summary.json").read_text())
        runs = page.locator("#data").evaluate(
            "el => JSON.parse(el.textContent).runs.slice(0,2).map(r=>[r.label,r.agents.length])"
        )
        if len(runs) != 2 or any(n != hi - lo + 1 for _, n in runs):
            raise ValueError("Report and player clock disagree")
        provenance = {
            "branch": "jax",
            "algorithm": " / ".join(label for label, _ in runs),
            "checkpoints": {label: report["methods"][label]["sha256"] for label, _ in runs},
            "summary_sha256": digest(SOURCE / "summary.json"),
        }
    else:
        if hi - lo not in (len(trace["frames"]), len(trace["frames"]) - 1):
            raise ValueError(f"Clock {lo}..{hi} and {len(trace['frames'])} samples disagree")
        provenance = {
            "branch": trace["branch"],
            "algorithm": trace["algorithm"],
            "checkpoint_sha256": trace["sha256"],
            "trace_sha256": digest(SOURCE / "trace.json"),
        }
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
        **provenance,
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


# Collection may finish early. The MP4 always retains the entire evaluation.
# Trim the stationary end of these published episodes only, by video digest.
END_TICKS = {
    "842e52287205597d374e30495e2dca950c7fcabd3812e64b5eafee9032599606": 400,  # edics
    "988c0ed1a6ffad62a2a7e15848876aac4ff9a894c48901da38a1e52743584e0a": 431,  # drl-ec3
    "2c5f6da23d6beb5ae47a70bd1e19e843d51b164e8f737f817e61b518edcbeb38": 431,  # e-divert
    "0a5cdb550bdb1c04941b0165dee25303ab22a24356d49b9ec5ce6c04615021bc": 431,  # drl-efresh
    "e2db7ff0e62e8c12df025da0edffc888428fd96483beec57b1c08700c84ef17b": 442,  # jppo-convntm
    "2a3dcae5e0f83b4a806b9f3bfb4bde88301676d3078766ebf41a3bd8954cfcc1": 380,  # drl-mtvcs
}


def preview(source, dest, info):
    """Sample actual frames and verify the decoded, looping README preview."""
    video = source / "replay.mp4"
    if digest(video) != info["video_sha256"]:
        raise ValueError("The MP4 differs from its recorded run")
    ticks = info["ticks"]
    stop = END_TICKS.get(info["video_sha256"], ticks[-1])
    last = next(i for i, tick in enumerate(ticks) if tick >= stop)
    if last < 1:
        raise ValueError("A preview needs at least two frames")
    output = dest / "replay.gif"
    for width, limit in ((832, 80), (768, 56), (704, 40)):
        count = min(last + 1, limit)
        delay = min(50, round(1200 / count))  # GIF clock is in centiseconds.
        # Select nearest source frames, including both endpoints. A fixed
        # palette and ordered dither keep static street labels from flickering.
        steps = count - 1
        filters = (
            f"select='eq(n,round(round(n*{steps}/{last})*{last}/{steps}))*lte(n,{last})',"
            f"settb=1/100,setpts=N*{delay},scale={width}:-1:flags=lanczos,split[a][b];"
            "[a]palettegen=stats_mode=full[palette];"
            "[b][palette]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-y",
                "-threads",
                "2",
                "-i",
                video,
                "-filter_complex_threads",
                "2",
                "-filter_complex",
                filters,
                "-fps_mode",
                "passthrough",
                "-enc_time_base",
                "1:100",
                "-loop",
                "0",
                "-final_delay",
                str(delay),
                output,
            ],
            check=True,
        )
        if output.stat().st_size <= 5_000_000:
            break
    else:
        raise ValueError("Preview exceeds the README size budget")
    with Image.open(output) as gif:
        if gif.n_frames != count or gif.info.get("loop") != 0:
            raise ValueError("Incomplete or non-looping GIF")
        distinct = set()
        for i in range(count):
            gif.seek(i)
            if gif.info.get("duration") != delay * 10:
                raise ValueError(f"Unexpected GIF timing at frame {i}")
            distinct.add(hashlib.sha256(gif.convert("RGB").tobytes()).digest())
        if len(distinct) < min(count, 8):
            raise ValueError("Static GIF")
    info.update(
        gif_sha256=digest(output), gif_frames=count, gif_delay_ms=delay * 10, gif_last_tick=ticks[last]
    )


def main():
    if sys.argv[1:] == ["--preview"]:
        info = json.loads((SOURCE / "recording.json").read_text())
        preview(SOURCE, DEST, info)
    else:
        trace = None if sys.argv[1:] == ["--report"] else json.loads((SOURCE / "trace.json").read_text())
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/chromium", args=["--disable-gpu", "--disable-background-networking"]
            )
            info = record(browser, trace)
            browser.close()
        preview(DEST, DEST, info)
    (DEST / "recording.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    print(info["branch"], info["unique_screens"], "unique frames", info["video_sha256"])


if __name__ == "__main__":
    main()
