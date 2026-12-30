"""Build a portable offline gallery from a verified snapshot session and the JAX checkout."""

import argparse
import json
import shutil
import zipfile
from html import escape
from pathlib import Path

from mcs.recording import check_distinct, inspect

# Branch, optional showcase subdirectory, short title, description.
SCENES = [
    ("jax", "", "KAIST · 封路与返航", "4 机 4 车 / 92 名移动用户 / 低电量"),
    ("jax", "sf", "旧金山 · 单行道路网", "4 机 4 车 / 536 条移动轨迹 / 专训和迁移"),
    ("jax-hi-madrl", "", "NCSU · 空地中继", "双机双车 / 路网行动 / 采集与中继分配"),
    ("jax-drl-disastervc", "", "KAIST · 灾后感知", "三机四个高度层 / 旋转视角 / 模拟楼体"),
    ("jax-human-drone-sc", "", "校园 · 人机分工", "六机协作 / 25 米网格汇总行人"),
    ("jax-gcrl-min-aoi", "", "NCSU · 人流预测", "双机联合决策 / 预测格与实际位置"),
    ("jax-madrl-posvcs", "", "Site 2 · 室内巡检", "F3 与 F4 同步平面图 / 电梯换层"),
    ("jax-drl-ucs-aoi-threshold", "sf", "旧金山 · 时限队列", "归一化地理参照 / 可切回原始等比坐标"),
    ("jax-attconvlstm", "", "旧金山 · 流量预测", "32 × 32 网格 / 流入、流出和误差"),
    ("jax-time-aware-location-prediction", "", "Stockholm · 首站预测", "每日签到 / 8 × 8 区域汇总"),
    ("jax", "6d3c", "KAIST · 6 机 3 车", "同场比较 MA-BPTT 和 MAPPO"),
    ("jax", "8d8c", "KAIST · 8 机 8 车", "同场比较本队形专训和迁移"),
]

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>移动群智感知 · 离线地图回放</title>
<style>
*{box-sizing:border-box}body{background:#f3f6f6;color:#143148;margin:0 auto;max-width:1340px;
padding:32px 3%;font:15px/1.6 system-ui,sans-serif}
small{color:#146b63;letter-spacing:.1em;font-weight:700}h1{font-size:clamp(25px,4vw,36px);margin:4px 0}
header{margin-bottom:24px}main{display:grid;gap:22px;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr))}
article{background:white;border:1px solid #dae3e5;border-radius:12px;overflow:hidden}
img{display:block;width:100%;aspect-ratio:1280/900}section{padding:12px 18px 18px}
h2{font-size:20px;margin:0}p{color:#4b6877;margin:4px 0 14px}
nav{display:flex;gap:16px;align-items:center}a{color:#006f69;text-underline-offset:4px}
nav a:first-child{background:#006f69;color:#fff;text-decoration:none;border-radius:6px;padding:6px 12px}
footer{margin-top:26px;color:#566d7a;font-size:13px}
</style><header><small>MOBILE CROWDSENSING</small><h1>移动群智感知 · 离线地图回放</h1>
点击场景进入交互回放。也可以直接播放录屏，或打开逐帧数据核对动作和指标。</header>
<main>__CARDS__</main>
<footer>OpenFreeMap · © OpenMapTiles · © OpenStreetMap contributors · San Francisco Public Works / DataSF
<br>校园与市政道路的采集时间和底图可能不同。各场景的坐标、约束与数据来源见仓库 docs/maps.md。</footer>
</html>"""


def pack(source, output, archive):
    published = {item["branch"]: item for item in json.loads(Path("docs/recordings.json").read_text())}
    cards, entries, paths = [], [], []
    for branch, variant, title, desc in SCENES:
        root = Path(".") if branch == "jax" else source / branch
        info = inspect(root, branch, variant=variant)
        if branch != "jax":
            expected = published[branch]
            if variant:
                expected = expected[variant]
            if not all(expected.get(k) == v for k, v in info.items()):
                raise ValueError(f"Use the snapshot in scripts/branches.tsv for {branch}")
        entries.append(info)
        key = branch + ("-" + variant if variant else "")
        folder = output / key
        folder.mkdir(parents=True, exist_ok=True)
        src = root / "showcase" / variant
        for name in ("replay.html", "replay.mp4", "replay.gif", "poster.jpg", "trace.json", "recording.json"):
            paths.append(folder / name)
            shutil.copyfile(src / name, paths[-1])
        cards.append(f"""<article><a href="{key}/replay.html">
<img loading="lazy" src="{key}/replay.gif" alt="{escape(title)}"></a>
<section><h2>{escape(title)}</h2><p>{escape(desc)}</p>
<nav><a href="{key}/replay.html">交互回放</a><a href="{key}/replay.mp4">MP4</a>
<a href="{key}/trace.json">{info['frames']} 帧数据</a></nav></section></article>""")
    check_distinct(entries)
    paths.append(output / "index.html")
    paths[-1].write_text(PAGE.replace("__CARDS__", "\n".join(cards)))
    if archive:
        with zipfile.ZipFile(output.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
            for path in paths:
                z.write(path, path.relative_to(output))
    print(f"Open {paths[-1]} for {len(cards)} offline scenes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/map-replays"))
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()
    pack(args.snapshot, args.out, args.zip)
