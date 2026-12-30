"""Cross-check all independently regenerated recordings and make a local gallery."""

import argparse
import json
from html import escape
from pathlib import Path
from urllib.parse import quote

from mcs.recording import check_distinct, sha256

REPO = "https://github.com/superboySB/Awesome-Mobile-Crowdsensing"


def gallery_markdown(entries):
    rows = [
        "# 18 项实验录屏",
        "",
        (
            "点击动图打开对应提交的 MP4。HTML 下载后可离线逐帧检查。列出的帧数是完整推理记录长度，"
            "长序列的 MP4 最多取 181 帧。循环预览从同一视频中等间隔取帧，部分任务省去采集结束后的等待。"
        ),
        "",
        (
            "[地图与轨迹](maps.md) · [实验结果和限制](../README.md#6-相关复现) · [模型和回放校验值](recordings.json) · "
            "[上游代码与数据来源](bit-mcs.md)"
        ),
        "",
    ]
    for i in range(0, len(entries), 2):
        pair = entries[i : i + 2]
        titles, pictures, actions = [], [], []
        for item in pair:
            name, commit = item["branch"], item["commit"]
            head = f"{REPO}/blob/{commit}"
            media = head + "/showcase"
            titles.append(f"[{name}]({head}/README.md)")
            pictures.append(f"[![{name}](previews/{name}.gif)]({media}/replay.mp4)")
            actions.append(
                f"{item['frames']} 帧 · [MP4]({media}/replay.mp4) · [HTML]({media}/replay.html)"
                f" · [轨迹]({media}/trace.json) · [模型]({head}/{item['checkpoint']})"
            )
            if "sf" in item:
                actions[-1] += (
                    f"<br>旧金山 · [MP4]({media}/sf/replay.mp4) · [HTML]({media}/sf/replay.html)"
                    f" · [轨迹]({media}/sf/trace.json)"
                )
        rows.extend([" | ".join(titles), "--- | ---", " | ".join(pictures), " | ".join(actions), ""])
    return "\n".join(rows)


def gallery(root, folders, entries):
    cards = []
    for directory, item in zip(folders, entries, strict=True):
        name = escape(item["branch"])
        task = escape(item["algorithm"])
        path = quote(directory) + "/showcase"
        extra = f' · <a href="{path}/sf/replay.html">旧金山</a>' if "sf" in item else ""
        cards.append(f"""<article>
<a href="{path}/replay.html"><img loading="lazy" src="{path}/replay.gif" alt="{task}"></a>
<h2>{name}</h2><p>{task} · {item["frames"]} 帧</p>
<a href="{path}/replay.html">交互回放</a> · <a href="{path}/replay.mp4">MP4</a> ·
<a href="{path}/trace.json">原始记录</a>{extra}
</article>""")
    (root / "index.html").write_text(
        """<!doctype html>
<html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mobile Crowdsensing · 离线回放</title>
<style>
body{font:16px/1.55 system-ui;background:#f1f3f3;color:#122b40;max-width:1500px;margin:auto;padding:2vw}
main{display:grid;gap:1.6rem;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr))}
article{background:white;padding:1rem;border:1px solid #d4dedc;border-radius:14px}
img{width:100%;border-radius:6px;aspect-ratio:64/45}
a{color:#006157}h2{font-size:1.2rem;margin:.5rem 0}p{margin:.5rem 0}
</style>
<h1>Mobile Crowdsensing · 本地复核</h1>
<p>点击预览查看各模型实际决策。每个任务均已在独立目录重新运行，原始轨迹与发布文件一致。</p>
<main>"""
        + "\n".join(cards)
        + "</main></html>\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--branch", default="all")
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    tasks = [line.split()[:2] for line in Path("scripts/branches.tsv").read_text().splitlines()]
    index = Path("docs/recordings.json")
    folders, entries = [], []
    for name, commit in tasks:
        if args.branch not in ("all", name):
            continue
        folders.append(name)
        data = json.loads((args.root / name / "runs" / "recording-check.json").read_text())
        if data["branch"] != name:
            raise ValueError(name)
        if name == "jax-drl-ucs-aoi-threshold":
            extra = json.loads((args.root / name / "runs" / "recording-sf.json").read_text())
            if extra["branch"] != name:
                raise ValueError(name)
            data["sf"] = extra
        entries.append(dict(data, commit=commit))
    if not entries:
        raise ValueError("No recording checked")
    check_distinct(entries + [entry["sf"] for entry in entries if "sf" in entry])
    if args.export:
        (args.root / "recordings.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n")
        if args.branch == "all":
            (args.root / "gallery.md").write_text(gallery_markdown(entries))
            previews = args.root / "previews"
            previews.mkdir(exist_ok=True)
            for name in folders:
                for asset, suffix in (("poster.jpg", "jpg"), ("replay.gif", "gif")):
                    image = args.root / name / "showcase" / asset
                    (previews / f"{name}.{suffix}").write_bytes(image.read_bytes())
    else:
        recorded = {x["branch"]: x for x in json.loads(index.read_text())}
        for entry in entries:
            if recorded.get(entry["branch"]) != entry:
                raise ValueError(f"Published metadata differs for {entry['branch']}")
            for suffix, field in ((".jpg", "poster_sha256"), (".gif", "gif_sha256")):
                if sha256(Path("docs/previews") / (entry["branch"] + suffix)) != entry[field]:
                    raise ValueError(f"Wrong preview for {entry['branch']}")
        if args.branch == "all" and Path("docs/gallery.md").read_text() != gallery_markdown(entries):
            raise ValueError("Gallery does not match the published versions")
    gallery(args.root, folders, entries)
    print("Verified", len(entries), "individual recordings. Open", args.root / "index.html")


if __name__ == "__main__":
    main()
