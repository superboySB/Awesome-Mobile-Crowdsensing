"""Offline, paired playback of recorded MCS decisions and WGS84 track export."""

import json
from html import escape
from pathlib import Path

import numpy as np

from . import atlas, tracks

METRICS = ("aoi", "violation", "response", "energy")
MAP_KEYS = (
    "city",
    "bounds",
    "extent",
    "nodes",
    "edges",
    "zones",
    "stations",
    "n_drones",
    "dt",
)


def from_trace(world, label, trace):
    """Adapt the second result of episode.evaluate(..., trace=True) after the JAX scan."""
    from .world import DT

    start, stats, (states, actions, links, relay) = trace
    c, scene = world.c, world.map
    steps = np.arange(1, c.horizon + 1)

    def prepend(values, initial):
        return np.concatenate((np.asarray(initial)[None], np.asarray(values)))

    def history(name):
        return prepend(getattr(states, name), getattr(start, name))

    if c.road and c.cars:
        # Verify each move on the simulator graph, including turn direction.
        node = history("node")
        expected = np.asarray(scene.neighbors)[node[:-1], np.asarray(actions)[:, c.drones :]]
        if not np.array_equal(node[1:], expected) or not np.array_equal(
            history("pos")[:, c.drones :], np.asarray(scene.nodes)[node]
        ):
            raise ValueError("A recorded car left its directed road graph")
    age, wait, served = history("age"), history("wait"), history("served")
    calls = (np.arange(c.horizon + 1)[:, None] >= np.asarray(world.when)) & (served == 0)
    charging = np.zeros_like(actions, dtype=bool)
    if c.charging:
        distance = np.linalg.norm(np.asarray(states.pos)[:, :, None, :] - np.asarray(world.stations), axis=-1)
        charging = (np.asarray(actions) == 0) & (distance.min(-1) <= 100.0)
    return {
        "label": label,
        "city": c.city,
        "legacy_grid": c.legacy_grid,
        "mode": c.mode,
        "dt": DT,
        "n_drones": c.drones,
        "battery": c.battery,
        "road_map": c.road_map if c.road else None,
        "charging": prepend(charging, np.zeros(c.agents, bool)),
        **{k: np.asarray(getattr(scene, k)) for k in ("bounds", "extent", "nodes", "edges", "zones")},
        "stations": np.asarray(world.stations),
        "agents": history("pos"),
        "energy": history("energy") / c.battery,
        "poi": np.concatenate((np.asarray(scene.xy), history("events")), axis=1),
        "aoi": np.concatenate((age, wait), axis=1),
        "visible": np.concatenate((np.ones_like(age, bool), calls), axis=1),
        "emergency": np.concatenate((np.zeros_like(age, bool), calls), axis=1),
        "links": prepend(links, np.zeros(links.shape[1:], bool)),
        "relay": prepend(relay, np.zeros(relay.shape[1:], bool)),
        "metrics": {
            "aoi": np.r_[age[0].mean(), np.cumsum(np.asarray(stats["aoi"]), dtype=float) / steps],
            "violation": np.r_[0.0, np.cumsum(np.asarray(stats["violation"]), dtype=float) / steps],
            "response": served.sum(-1) / max(1, world.e),
            "energy": np.r_[0.0, np.cumsum(np.asarray(stats["energy"]), dtype=float)],
        },
    }


def _validate(runs):
    if not runs:
        raise ValueError("Replay needs at least one recorded episode")
    first = runs[0]
    frames, agents, _ = np.shape(first["agents"])
    drones = int(first["n_drones"])
    if frames < 2 or float(first["dt"]) <= 0 or np.any(np.asarray(first["extent"]) <= 0):
        raise ValueError("Invalid replay duration or map extent")
    for run in runs:
        if any(not np.array_equal(run[k], first[k]) for k in MAP_KEYS):
            raise ValueError("Paired runs must share a map, team and time step")
        if not np.allclose(run["agents"][0], first["agents"][0]):
            raise ValueError("Paired runs must share initial agent positions")
        targets = np.shape(run["poi"])[1]
        shapes = {
            "agents": (frames, agents, 2),
            "energy": (frames, agents),
            "poi": (frames, targets, 2),
            "aoi": (frames, targets),
            "visible": (frames, targets),
            "emergency": (frames, targets),
            "links": (frames, agents, targets),
            "relay": (frames, drones, agents - drones),
        }
        for key, shape in shapes.items():
            if np.shape(run[key]) != shape:
                raise ValueError(f"Expected {key} with shape {shape}")
        for key in METRICS:
            if np.shape(run["metrics"][key]) != (frames,):
                raise ValueError(f"Expected metrics.{key} with {frames} values")


def _geojson(runs):
    """Keep visibility gaps separate. Times are relative to the episode start."""
    first = runs[0]
    features = []

    def add(kind, geometry, xy, **props):
        coords = tracks.wgs84(xy, first["bounds"], first["extent"]).round(8).tolist()
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": geometry, "coordinates": coords},
                "properties": dict(kind=kind, **props),
            }
        )

    if len(first["edges"]):
        roads = np.asarray(first["nodes"])[np.asarray(first["edges"], int)]
        add(
            "road",
            "MultiLineString",
            roads,
            source=_source(first),
            constrained=first.get("road_map") is not None,
        )
    for i, xy in enumerate(first["stations"]):
        add("charger", "Point", xy, index=i)
    for x, y, u, v in first["zones"]:
        add("no_fly", "Polygon", [[[x, y], [u, y], [u, v], [x, v], [x, y]]])

    dt, drones = float(first["dt"]), int(first["n_drones"])
    for run in runs:
        policy = str(run["label"])
        agents, poi = np.asarray(run["agents"]), np.asarray(run["poi"])
        times = np.arange(len(agents)) * dt
        fleet = tracks.Tracks(np.arange(agents.shape[1]), times, agents)
        distances = fleet.distance_m()
        for i, track in enumerate(agents.transpose(1, 0, 2)):
            add(
                "uav" if i < drones else "car",
                "LineString",
                track,
                policy=policy,
                index=i,
                time_s=times.tolist(),
                distance_m=float(distances[:, i].sum()),
                segment_speed_mps=(distances[:, i] / dt).tolist(),
                energy_ratio=np.asarray(run["energy"])[:, i].tolist(),
            )
        for j, visible in enumerate(np.asarray(run["visible"], bool).T):
            for start, stop in tracks.visible_intervals(visible):
                segment = poi[start:stop, j]
                single = len(segment) == 1
                add(
                    "poi",
                    "Point" if single else "LineString",
                    segment[0] if single else segment,
                    policy=policy,
                    index=j,
                    time_s=times[start:stop].tolist(),
                    aoi_steps=np.asarray(run["aoi"])[start:stop, j].tolist(),
                    emergency=np.asarray(run["emergency"], bool)[start:stop, j].tolist(),
                )
        for t, i, j in np.argwhere(run["links"]):
            add(
                "service",
                "LineString",
                [agents[t, i], poi[t, j]],
                policy=policy,
                time_s=float(times[t]),
                agent=int(i),
                poi=int(j),
            )
        for t, i, j in np.argwhere(run["relay"]):
            add(
                "relay",
                "LineString",
                [agents[t, i], agents[t, drones + j]],
                policy=policy,
                time_s=float(times[t]),
                uav=int(i),
                car=int(drones + j),
            )
    return {"type": "FeatureCollection", "features": features}


def _source(run):
    if run["city"] == "sf":
        return "San Francisco · " + ("Legacy grid" if run.get("legacy_grid") else "DataSF / SF Public Works")
    if run["city"] == "kaist":
        return "KAIST · GraphML"
    return run["city"]


def _road_path(nodes, edges):
    return "".join(
        f"M{nodes[i][0]} {nodes[i][1]}L{nodes[j][0]} {nodes[j][1]}"
        for i, j in np.unique(np.sort(edges, axis=1), axis=0)
    )


def _project(runs):
    """Round only the on-screen locations. Use a single metric scale on both axes."""
    first = runs[0]
    extent = np.asarray(first["extent"], float)
    scale = float(480 / max(extent))
    center = np.array([280, 260])

    def points(xy):
        return (center + (np.asarray(xy, float) - extent / 2) * [scale, -scale]).round(2).tolist()

    data = {
        "source": _source(first),
        "map_credit": atlas.CREDIT if atlas.covers(first["city"], first["bounds"]) else None,
        "mode": first.get("mode", ""),
        "legacy_grid": first.get("legacy_grid", False),
        "dt": float(first["dt"]),
        "drones": int(first["n_drones"]),
        "battery": first.get("battery"),
        "road_map": first.get("road_map"),
        "bounds": np.asarray(first["bounds"]).tolist(),
        "extent": extent.tolist(),
        "scale": scale,
        "stations": points(np.asarray(first["stations"]).reshape(-1, 2)),
        "runs": [],
    }
    for r in runs:
        data["runs"].append(
            {
                "label": str(r["label"]),
                "agents": points(r["agents"]),
                "poi": points(r["poi"]),
                "aoi": np.asarray(r["aoi"]).tolist(),
                "energy": np.asarray(r["energy"]).tolist(),
                "charging": np.asarray(r.get("charging", np.zeros_like(r["energy"])), int).tolist(),
                "visible": np.asarray(r["visible"], int).tolist(),
                "emergency": np.asarray(r["emergency"], int).tolist(),
                "links": [np.argwhere(a).tolist() for a in r["links"]],
                "relay": [np.argwhere(a).tolist() for a in r["relay"]],
                "metrics": {k: np.asarray(r["metrics"][k]).tolist() for k in METRICS},
            }
        )
    # Draw coincident opposite directed road edges only once.
    edges = np.asarray(first["edges"], int).reshape(-1, 2)
    nodes = points(np.asarray(first["nodes"]).reshape(-1, 2))
    roads = _road_path(nodes, edges)
    (x, y), (u, v) = points([np.zeros(2), extent])
    drawing = [
        '<rect width="560" height="520" fill="#e5edf0"/>',
        f'<path d="M{x} {y}V{v}H{u}V{y}Z" fill="#f6f7f7" stroke="#657989"/>',
    ]
    city = first["city"]
    if data["map_credit"]:
        layer = atlas.svg_image(city, first["bounds"], x, v, u - x, y - v)
        drawing.append(f'<g id="cartography">{layer}</g>')
    if city == "kaist" and data["road_map"] and data["map_credit"]:
        from .data import load_scene

        # Compare coordinates rather than node IDs, which change after a closure.
        intact = load_scene("kaist", "fixed", 1)
        whole = points(intact.nodes)
        open_links = {(tuple(nodes[i]), tuple(nodes[j])) for i, j in edges}
        closed = [(i, j) for i, j in intact.edges if (tuple(whole[i]), tuple(whole[j])) not in open_links]
        all_roads = _road_path(whole, np.asarray(closed, int).reshape(-1, 2))
        drawing.append(
            f'<path class="street" d="{all_roads}" stroke="#cd4a60" '
            'stroke-width="1.6" fill="none" stroke-dasharray="3 3"/>'
        )
    thickness = 0.67 if city == "sf" else 1.75
    drawing.append(
        f'<path class="street" d="{roads}" stroke="#567c9b" stroke-width="{thickness}" fill="none"/>'
    )
    for zone in first["zones"]:
        (x, y), (u, v) = points(np.asarray(zone).reshape(2, 2))
        drawing.append(f'<path class="zone" d="M{x} {y}V{v}H{u}V{y}Z" fill="url(#hatch)" stroke="#c06b71"/>')
    for x, y in data["stations"]:
        drawing.append(f'<use href="#station" x="{x}" y="{y}"/>')
    return data, _SYMBOLS + '<g id="map">' + "".join(drawing) + "</g>"


_SYMBOLS = """
<pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse">
 <path d="M0 8L8 0" stroke="#ba676d" stroke-width="2" opacity=".6"/>
</pattern>
<g id="station" stroke="#a3f08e" stroke-width="2">
 <rect x="-8" y="-8" width="16" height="16" rx="3" fill="#133d33"/>
 <path d="M-5 0H5M0 -5V5"/>
</g>
<g id="uav" stroke="#43eee2" stroke-width="2" fill="#0c2032">
 <path d="M-6 -6L6 6M-6 6L6 -6"/>
 <circle cx="-6" cy="-6" r="3"/><circle cx="-6" cy="6" r="3"/>
 <circle cx="6" cy="-6" r="3"/><circle cx="6" cy="6" r="3"/>
 <circle r="3" fill="#43eee2"/>
</g>
<g id="car" fill="#ffc165">
 <rect x="-8" y="-5" width="16" height="10" rx="3" stroke="#0c2032" stroke-width="2"/>
 <path d="M-4 -3H3L5 0H-4Z" fill="#422f21"/>
 <circle cx="-4" cy="5" r="2"/><circle cx="4" cy="5" r="2"/>
</g>
<circle id="poi" r="2.65" fill="#2852b7" stroke="white" stroke-width=".8"/>
<g id="alert">
 <path d="M0 -8L8 0L0 8L-8 0Z" fill="#ff737b" stroke="#481921"/>
 <path d="M0 -4V1M0 2V4" stroke="#481921" stroke-width="2"/>
</g>
"""


def _summary(data, symbols):
    """Standalone final-state comparison suitable for embedding in Markdown."""
    runs = data["runs"][:2]
    w = 592 * len(runs) + 32
    duration = (len(runs[0]["agents"]) - 1) * data["dt"]
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="756" viewBox="0 0 {w} 756" '
            'font-family="DejaVu Sans, sans-serif" fill="#eef8ff">'
        ),
        f'<defs>{symbols}</defs><rect width="100%" height="100%" rx="16" fill="#081725"/>',
        f'<text x="32" y="37" font-size="18">{escape(data["source"])} · {duration:g} s</text>',
    ]
    for k, run in enumerate(runs):
        svg.append(
            f'<g transform="translate({32 + 592 * k} 60)">'
            f'<text y="24" font-size="23" font-weight="bold">{escape(run["label"])}</text>'
            '<g transform="translate(0 42)"><use href="#map"/>'
        )
        for (x, y), shown, alert in zip(run["poi"][-1], run["visible"][-1], run["emergency"][-1]):
            if shown:
                symbol = "alert" if alert else "poi"
                svg.append(f'<use href="#{symbol}" x="{x}" y="{y}"/>')
        for i, track in enumerate(zip(*run["agents"])):
            air = i < data["drones"]
            symbol, color = ("uav", "#008578") if air else ("car", "#df6500")
            points = " ".join(f"{x},{y}" for x, y in track)
            x, y = track[-1]
            svg.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" opacity=".68" '
                f'stroke-width="2"/><use href="#{symbol}" x="{x}" y="{y}"/>'
            )
        svg.append("</g>")
        for j, (metric, label) in enumerate(
            zip(METRICS, ["AoI (steps)", "Violation", "Response", "Energy (kJ)"])
        ):
            value = run["metrics"][metric][-1]
            fmt = f"{value:.1%}" if j in (1, 2) else f"{value:.2f}"
            svg.append(
                f'<text x="{j * 142}" y="595" fill="#a6bdd0" font-size="16">{label}</text>'
                f'<text x="{j * 142}" y="624" font-size="21">{fmt}</text>'
            )
        svg.append("</g>")
    for i, (symbol, name) in enumerate(
        zip(
            ["uav", "car", "poi", "alert", "station"],
            ["UAV", "Car", "PoI", "Pending", "Charger"],
        )
    ):
        x = 43 + i * 111
        svg.append(f'<use href="#{symbol}" x="{x}" y="721"/><text x="{x + 16}" y="727">{name}</text>')
    if data.get("map_credit"):
        svg.append(f'<text x="{w - 32}" y="749" font-size="12" text-anchor="end">{atlas.CREDIT}</text>')
    return "".join(svg) + "</svg>\n"


def render(runs: list[dict], output: str | Path) -> None:
    """Write standalone .html, a .geojson with all policies, and a .svg of the first pair."""
    _validate(runs)
    data, symbols = _project(runs)
    payload = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    html = _HTML.replace("<!--symbols-->", symbols).replace("<!--data-->", payload)
    output = Path(output).with_suffix(".html")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    output.with_suffix(".svg").write_text(_summary(data, symbols), encoding="utf-8")
    if runs[0]["bounds"] is None:
        return  # Synthetic, local-metre coordinates have no WGS84 transform.
    geo = json.dumps(_geojson(runs), allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    output.with_suffix(".geojson").write_text(geo, encoding="utf-8")


_HTML = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>空地协同感知 · 同场回放</title>
<style>
:root{--ink:#132f45;--dim:#4f697b;--line:#cbdadf;--teal:#006f69;--orange:#ad4e13}
*{box-sizing:border-box}
body{margin:0;background:#edf3f5;color:var(--ink);font:14px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1210px;margin:auto;padding:16px 24px 44px}
.row,header,nav,aside,.head,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
header,.head{justify-content:space-between}
h1,h2,p{margin:0}h1{font-size:clamp(22px,2.5vw,31px)}h2{font-size:17px}
.tag{font:600 12px/1.6 monospace;letter-spacing:.16em;color:var(--teal)}
header small{display:block;text-align:right}
#credit{font:12px/1.6 system-ui;color:#496477}
#credit a{color:inherit}
#toggles{gap:10px}.street{opacity:.75}
body.no-roads .street,body.no-map #cartography{display:none}
body.no-map .street{opacity:1}
body.sf .street{opacity:.46}
small,.note,footer,aside{font-size:13px;color:var(--dim)}
button,select{border:1px solid var(--line);color:var(--ink);font:inherit;background:white;padding:6px 10px;border-radius:7px;cursor:pointer;max-width:100%}
button:hover,select:hover{border-color:var(--teal)}
:focus-visible{outline:3px solid #2fb2ce;outline-offset:2px}
nav,section,article{border-radius:14px;background:white;border:1px solid var(--line)}
nav{padding:8px 16px;margin:10px 0}
#play{background:var(--teal);color:white;border-color:var(--teal);font-weight:600;min-width:72px}
#clock{font:600 16px monospace;min-width:118px;text-align:center}
input{cursor:pointer;accent-color:var(--teal);margin:0 5px 0 0;vertical-align:middle}
input[type=checkbox]{width:16px;height:16px}
#time{flex:1 1 160px;min-width:120px}
aside{margin:0 0 12px;justify-content:space-between}aside button,aside select{padding:3px 8px}
.legend{gap:9px} .legend svg{width:21px;height:21px;vertical-align:middle;background:#122b40;border-radius:4px;margin-right:4px}
#pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
#pair.single{grid-template-columns:1fr;max-width:680px;margin:auto}
section{overflow:hidden}
.head{padding:12px 16px}.head select{font-size:16px;font-weight:650;color:var(--accent);max-width:65%;overflow:hidden;text-overflow:ellipsis}
.readings{display:grid;grid-template-columns:repeat(4,1fr);padding:0 16px 12px;gap:6px}
.readings strong{display:block;font-size:19px}
.map{display:block;width:100%;touch-action:none;cursor:crosshair}
.map:active{cursor:grabbing}
.hint{min-height:40px;padding:10px 15px;color:#44647b;font-size:13px}
article{margin:16px 0;padding:14px 16px}
#chart{display:block;width:100%;height:134px;cursor:crosshair}
footer{line-height:1.9}
@media(max-width:870px){
 main{padding:14px} #pair{grid-template-columns:1fr}header small{text-align:left}
 nav,.row,aside{gap:8px}#time{flex-basis:100%;order:4} .head{padding:10px}
 .readings{padding:0 10px 10px}.readings strong{font-size:16px}
 .hint{min-height:58px} .note,small{font-size:12px}
}
</style>
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs><!--symbols--></defs></svg>
<main>
<header>
 <div><div class="tag">MOBILE CROWDSENSING</div><h1>空地协同感知 · 同场回放</h1></div>
 <div><b id="scene"></b><small id="source"></small><small id="credit"><a href="https://openfreemap.org/">OpenFreeMap</a> · <a href="https://openmaptiles.org/">© OpenMapTiles</a> · <a href="https://www.openstreetmap.org/copyright">© OpenStreetMap contributors</a></small></div>
</header>
<nav aria-label="回放控制">
 <button id="play">播放</button><button id="prev" aria-label="上一步">−1</button><button id="next" aria-label="下一步">+1</button>
 <output id="clock"></output><input id="time" type="range" min="0" step="1" aria-label="仿真步">
 <select id="speed" aria-label="播放速度"><option value="1">1 步/秒</option><option value="4" selected>4 步/秒</option>
 <option value="8">8 步/秒</option><option value="16">16 步/秒</option></select>
 <label><input type="checkbox" id="loop">循环</label>
</nav>
<aside>
 <div class="legend">
 <span><svg><use href="#uav" x="10" y="10"/></svg>无人机</span>
 <span><svg><use href="#car" x="10" y="10"/></svg>地面车</span>
 <span><svg><use href="#poi" x="10" y="10"/></svg>感知点</span>
 <span><svg><use href="#alert" x="10" y="10"/></svg>待响应</span>
 <span><svg><use href="#station" x="10" y="10"/></svg>充电站</span>
 <span><svg><rect width="21" height="21" fill="url(#hatch)"/></svg>禁飞区</span>
 </div>
 <div class="row" id="toggles">
 <label><input type="checkbox" id="base" checked>底图</label>
 <label><input type="checkbox" id="roads" checked>路网</label>
 <label><input type="checkbox" id="people">人流轨迹</label>
 <label><input type="checkbox" id="links" checked>服务与中继</label>
 <select id="trail" aria-label="轨迹长度"><option value="0">全部轨迹</option><option value="12" selected>近 12 步</option><option value="-1">隐藏轨迹</option></select>
 <button id="reset">复位地图</button>
 </div>
</aside>
<div id="pair"></div>
<article>
 <div class="row"><h2>累计指标</h2>
 <select id="metric" aria-label="对比指标"><option value="aoi">平均 AoI（步）</option><option value="violation">超阈率</option>
 <option value="response">应急响应率</option><option value="energy">用电量（kJ）</option></select>
 <div class="row" id="labels"></div></div>
 <canvas id="chart" aria-label="按仿真步比较所选指标，点击跳转"></canvas>
</article>
<footer>空格播放或暂停，左右键单步移动，点击曲线跳转。拖动地图平移，滚轮同步缩放，指向目标查看经纬度、信息年龄或剩余电量。
绿色圆环表示本时隙在充电，红色圆环表示电量耗尽。响应率按已响应数除以全局总请求数计算。
蓝色细线是仿真道路，红色虚线是 KAIST 封闭路段。勾选人迹查看感知点移动，蓝色虚线表示本步成功采集或响应，紫色虚线表示无人机与车辆间的实际中继。应急点响应后消失。轨迹按决策时刻直线连接，图中为单局记录。</footer>
</main>
<script type="application/json" id="data"><!--data--></script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const d=JSON.parse($("data").textContent), runs=d.runs, last=runs[0].agents.length-1;
const cards=[], colours=["#006f69","#ad4e13"], fields=["aoi","violation","response","energy"];
let frame=last, playing=false, timer, view=[0,0,560,520], drag=null;
$("source").textContent=d.source+(d.road_map===null?" · 自由移动":d.source.startsWith("KAIST")?" · 路网 "+d.road_map:d.legacy_grid?" · 合成网格":" · 有向路网")+(d.battery?" · 每台 "+(d.battery/1000)+" kJ":"");
$("scene").textContent=d.drones+" 架无人机 · "+(runs[0].agents[0].length-d.drones)+" 辆车 · 每步 "+d.dt+" 秒";
$("time").max=last;
if(!d.map_credit){$("credit").remove();$("base").parentNode.remove()}
else $("base").onchange=()=>document.body.classList.toggle("no-map",!$("base").checked);
if(d.source.startsWith("San Francisco"))document.body.classList.add("sf");
$("roads").onchange=()=>document.body.classList.toggle("no-roads",!$("roads").checked);
if(d.road_map===null){$("roads").checked=false;$("roads").onchange()}
if(d.mode!=="mobile")$("people").parentNode.hidden=true;
$("scene").textContent+=" · "+runs[0].visible[0].filter(Boolean).length+" 个感知点"+(d.mode==="random"?" · 随机点":d.mode==="static"||d.mode==="arrival"?" · 归一化点位":"");
if(runs.length===1)$("pair").className="single";
function value(k,v){
 return k==="response"||k==="violation" ? (100*v).toFixed(1)+"%" : v.toFixed(2);
}
function icon(name,[x,y]){
 return `<use href="#${name}" x="${x}" y="${y}"/>`;
}
function draw(card){
 const r=runs[card.select.selectedIndex], a=r.agents[frame], points=r.poi[frame];
 const visible=r.visible[frame], alert=r.emergency[frame];
 card.values.forEach((e,i)=>e.textContent=value(fields[i],r.metrics[fields[i]][frame]));
 card.stats.textContent="待响应 "+alert.filter((x,i)=>x&&visible[i]).length+" · 服务 "+r.links[frame].length+" · 充电 "+r.charging[frame].filter(Boolean).length;
 card.map.setAttribute("viewBox",view.join(" "));
 const span=+$("trail").value, start=span>0?Math.max(0,frame-span):0;
 let shapes="";
 if($("people").checked){
   const recent=r.poi.slice(Math.max(0,frame-12),frame+1);
   points.forEach((p,i)=>{
     if(visible[i]&&!alert[i])shapes+=`<polyline points="${recent.map(row=>row[i]).join(" ")}" fill="none" stroke="#365db8" opacity=".55" stroke-width="1.2"/>`;
   });
 }
 if(span>=0){
   const path=r.agents.slice(start,frame+1);
   a.forEach((p,i)=>{
     shapes+=`<polyline points="${path.map(row=>row[i]).join(" ")}" fill="none"
     stroke="${i<d.drones?"#008578":"#e15b05"}" opacity=".94" stroke-width="2.45" stroke-linejoin="round"/>`;
   });
 }
 points.forEach((p,i)=>{if(visible[i]&&!alert[i])shapes+=icon("poi",p)});
 if($("links").checked){
   const line=(p,q,c)=>`<path d="M${p}L${q}" stroke="${c}" stroke-width="1.7" stroke-dasharray="4 2"/>`;
   for(const [i,j] of r.links[frame]){
     shapes+=line(a[i],points[j],"#1556a6");
     shapes+=`<circle cx="${points[j][0]}" cy="${points[j][1]}" r="5" fill="none" stroke="#1556a6"/>`;
   }
   for(const [i,j] of r.relay[frame])shapes+=line(a[i],a[d.drones+j],"#8c29bf");
 }
 points.forEach((p,i)=>{if(visible[i]&&alert[i])shapes+=icon("alert",p)});
 a.forEach((p,i)=>{
   const empty=r.energy[frame][i]<=0, active=r.charging[frame][i];
   if(empty||active) shapes+='<circle cx="'+p[0]+'" cy="'+p[1]+'" r="13" fill="none" stroke="'+(empty?"#ff737b":"#a3f08e")+'" stroke-width="3"/>';
   shapes+=icon(i<d.drones?"uav":"car",p);
 });
 card.map.querySelector("g").innerHTML=shapes;
 const metres=100/d.scale*view[2]/560;
 const length=[1,2,5,10,20,50,100,200,500,1000,2000].filter(m=>m<=metres).pop()||1;
 card.scale.setAttribute("d",`M14 495v4h${length*d.scale*560/view[2]}v-4`);
 card.distance.textContent=length+" m";
 card.hint.textContent="无人机与车辆剩余电量 "+r.energy[frame].map(v=>Math.round(100*v)+"%").join(" · ");
}
function locate(e,map){
 const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(map.getScreenCTM().inverse());
 return [p.x,p.y];
}
function inspect(card,[x,y]){
 const r=runs[card.select.selectedIndex];
 const xy=[(x-280)/d.scale+d.extent[0]/2,(260-y)/d.scale+d.extent[1]/2];
 const coordinates=d.bounds?xy.map((v,i)=>(d.bounds[0][i]+v/d.extent[i]*(d.bounds[1][i]-d.bounds[0][i])).toFixed(5)+"°").join(", "):xy.map(v=>v.toFixed(1)+" m").join(", ");
 let dist=12, info="";
 function near(p,s){
   const delta=Math.hypot(p[0]-x,p[1]-y);
   if(delta<=dist){dist=delta;info=s}
 }
 d.stations.forEach((p,i)=>near(p,"充电站 "+i));
 r.poi[frame].forEach((p,i)=>{
   if(r.visible[frame][i])near(p,(r.emergency[frame][i]?"应急点 ":"感知点 ")+i+" · AoI "+r.aoi[frame][i].toFixed(1)+" 步");
 });
 r.agents[frame].forEach((p,i)=>near(p,(i<d.drones?"无人机 ":"车辆 ")+i+" · 剩余 "+(100*r.energy[frame][i]).toFixed(1)+"%"));
 card.hint.textContent=coordinates+(info?"  /  "+info:"");
}
function viewport(x,y,w){
 const h=w*520/560;
 view=[Math.min(560-w,Math.max(0,x)),Math.min(520-h,Math.max(0,y)),w,h];
 cards.forEach(draw);
}
for(const [index,run] of runs.slice(0,2).entries()){
 const section=document.createElement("section");
 section.style.setProperty("--accent",colours[index]);
 section.innerHTML=`<div class="head"><select aria-label="策略 ${index+1}"></select><span class="note"></span></div>
 <div class="readings">${["AoI · 步","超阈率","响应率","用电 · kJ"].map(k=>`<div><small>${k}</small><strong></strong></div>`).join("")}</div>
 <svg class="map" viewBox="0 0 560 520" aria-label="路网轨迹">
 <svg width="560" height="520"><use href="#map"/><g></g></svg>
 <g fill="#173451" font-size="13" stroke="white" stroke-width="3" paint-order="stroke">
  <text x="14" y="489"></text><path stroke="#173451" stroke-width="2" fill="none"/>
  <text x="538" y="25" text-anchor="middle">N</text><path d="M538 31l-6 19 6-4 6 4Z"/>
 </g></svg><div class="hint"></div>`;
 $("pair").append(section);
 const q=s=>section.querySelector(s), map=q("svg svg");
 const card={map,select:q("select"),values:section.querySelectorAll("strong"),stats:q(".note"),hint:q(".hint"),
             scale:q("svg>g>path"),distance:q("text")};
 cards.push(card);
 runs.forEach((r,i)=>card.select.add(new Option(r.label,i)));
 card.select.selectedIndex=index;
 card.select.onchange=()=>seek(frame);
 map.onwheel=e=>{
   e.preventDefault();
   const [x,y]=locate(e,map), w=Math.min(560,Math.max(70,view[2]*Math.exp(e.deltaY*.002)));
   viewport(x-(x-view[0])*w/view[2],y-(y-view[1])*w/view[2],w);
 };
 map.onpointerdown=e=>{map.setPointerCapture(e.pointerId);drag=locate(e,map)};
 map.onlostpointercapture=()=>{drag=null};
 map.onpointermove=e=>{
   const [x,y]=locate(e,map);
   if(drag)viewport(view[0]+drag[0]-x,view[1]+drag[1]-y,view[2]);
   inspect(card,[x,y]);
 };
}
function chart(){
 const c=$("chart"), ctx=c.getContext("2d"), w=c.clientWidth, h=c.clientHeight, s=devicePixelRatio;
 c.width=w*s;c.height=h*s;ctx.scale(s,s);
 const key=$("metric").value;
 const lines=cards.map(card=>runs[card.select.selectedIndex]);
 const max=Math.max(.01,...lines.map(r=>r.metrics[key].reduce((a,b)=>Math.max(a,b),0)));
 const x=i=>55+(w-74)*i/last, y=v=>h-24-(h-40)*v/max;
 ctx.font="12px system-ui";ctx.fillStyle="#4f697b";ctx.strokeStyle="#d5e0e7";
 for(const v of [0,max/2,max]){
   ctx.fillText(value(key,v),0,y(v)+4);
   ctx.beginPath();ctx.moveTo(x(0),y(v));ctx.lineTo(x(last),y(v));ctx.stroke();
 }
 ctx.textAlign="center";
 for(const i of new Set([0,Math.round(last/2),last]))ctx.fillText(i,x(i),h-4);
 $("labels").replaceChildren();
 lines.forEach((r,j)=>{
   const span=document.createElement("b"); span.style.color=colours[j];
   span.textContent=r.label+"  "+value(key,r.metrics[key][frame]);$("labels").append(span);
   ctx.strokeStyle=colours[j];ctx.lineWidth=2;ctx.beginPath();
   r.metrics[key].forEach((v,i)=>ctx.lineTo(x(i),y(v)));ctx.stroke();
 });
 ctx.beginPath();ctx.moveTo(x(frame),7);ctx.lineTo(x(frame),h-24);
 ctx.strokeStyle="#132f45";ctx.lineWidth=1;ctx.stroke();
}
function seek(t){
 frame=Math.min(last,Math.max(0,Math.round(t)));
 $("clock").textContent=frame+"/"+last+" · "+(frame*d.dt)+" s";
 $("time").value=frame;cards.forEach(draw);chart();
}
function stop(){playing=false;clearTimeout(timer);$("play").textContent="播放"}
function move(t){stop();seek(t)}
function play(){
 if(playing)return stop();
 if(frame===last)seek(0);
 playing=true;$("play").textContent="暂停";
 function step(){
   seek(frame===last?0:frame+1);
   if(frame===last&&!$("loop").checked)return stop();
   timer=setTimeout(step,1000/+$("speed").value);
 }
 timer=setTimeout(step,1000/+$("speed").value);
}
$("chart").onclick=e=>move((e.offsetX-55)*last/($("chart").clientWidth-74));
$("play").onclick=play;$("prev").onclick=()=>move(frame-1);$("next").onclick=()=>move(frame+1);
$("time").oninput=()=>move(+$("time").value);$("reset").onclick=()=>viewport(0,0,560);
$("metric").onchange=chart;$("people").onchange=$("links").onchange=$("trail").onchange=()=>cards.forEach(draw);
window.onresize=chart;
window.onkeydown=e=>{
 if(e.target.matches("input,select,button"))return;
 if(e.code==="Space"){e.preventDefault();play()}
 if(e.code==="ArrowLeft")move(frame-1);
 if(e.code==="ArrowRight")move(frame+1);
};
seek(last);
</script>
</html>
"""
