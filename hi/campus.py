"""Render exact policy states over an offline WGS84 campus basemap."""

from html import escape
from pathlib import Path

from mcs.atlas import svg_image
from mcs.player import box, dot, encode, label, plot, route

from .maps import AREA

NAMES = {"NCSU": "北卡罗来纳州立大学 · 罗利", "purdue": "普渡大学 · 西拉法叶"}
FLEET = ("#1056d4", "#7339b9", "#d44b0c", "#b51555")
AGENTS = ("无人机 1", "无人机 2", "地面车 1", "地面车 2")
INK, TEAL, MUTED, PAPER = "#123347", "#006b66", "#446176", "#f3f6f7"
CREDIT = "OpenFreeMap · © OpenMapTiles · © OpenStreetMap contributors"
MAP_X, MAP_Y, MAP_WIDTH = 85, 38, 740
START = 54
FONT = "system-ui, Noto Sans CJK SC, sans-serif"


def dimensions(city):
    _, _, _, _, south_m, east_m = AREA[city]
    return MAP_WIDTH * south_m / east_m, MAP_WIDTH / east_m


def xy(city, pt):
    """SVG origin and the first simulation axis both point south."""
    scale = dimensions(city)[1]
    return pt[1] * scale, pt[0] * scale


def axes(city):
    west, south, east, north = AREA[city][:4]
    height, scale = dimensions(city)
    out = []
    for i in range(5):
        fraction = (i + 0.5) / 5
        x, y = fraction * MAP_WIDTH, fraction * height
        lon = west + (east - west) * fraction
        lat = north - (north - south) * fraction
        out.append(f'<path d="M{x} 0v-6 M0 {y}h-6" stroke="#758f99" stroke-width="1.3"/>')
        out.append(
            '<g class="longitude">' + label(x, -13, f"{-lon:.4f}°W", MUTED, 14, 500, "middle") + "</g>"
        )
        out.append(
            '<g class="latitude">' + label(-10, y + 5, f"{lat:.4f}°N", MUTED, 14, 500, "end") + "</g>"
        )
    length = 500 if city == "NCSU" else 200
    bar = length * scale
    out += [
        f'<g transform="translate(-70 {height + 4})" pointer-events="none">',
        box(0, 0, 190, 29, "#ffffffee", 5),
        f'<path class="scale" d="M9 9v10h{bar}v-10" fill="none" stroke="{INK}" stroke-width="2.4"/>',
        '<g class="scale-label">' + label(182, 20, f"{length} m", INK, 14, 700, "end") + "</g></g>",
        '<g transform="translate(-46 -26)" pointer-events="none">',
        box(-16, 0, 32, 55, "#ffffffee", 7) + label(0, 19, "N", INK, 16, 800, "middle"),
        f'<path d="M0 21L10 47L0 42L-10 47Z" fill="{INK}"/><path d="M0 21V42L10 47Z" fill="{TEAL}"/></g>',
    ]
    return "".join(out)


def basemap(data):
    city = data["city"]
    height, _ = dimensions(city)
    street = "".join(
        "M" + " ".join("{:.2f},{:.2f}".format(*xy(city, point)) for point in seg) for seg in data["roads"]
    )
    tile = svg_image(city.lower(), tuple(map(tuple, data["geo"]["bounds"])), 0, 0, MAP_WIDTH, height)
    return (
        f'<g class="basemap">{tile}</g>'
        f'<path class="streets" d="{street}" fill="none" stroke="#436880" stroke-opacity=".45" '
        'stroke-width="1.1" stroke-linejoin="round" stroke-linecap="round"/>'
    )


def map_frame(data, base, moment, key):
    city = data["city"]
    height, scale = dimensions(city)
    return (
        f'<g transform="translate({MAP_X} {MAP_Y})" data-map="{key}" data-height="{height}" data-scale="{scale}">'
        f'<clipPath id="crop{key}"><rect width="{MAP_WIDTH}" height="{height}"/></clipPath>'
        f'<g clip-path="url(#crop{key})"><g class="zoom">{base}<g class="moment">{moment}</g></g>'
        f'<rect width="{MAP_WIDTH}" height="{height}" fill="transparent" class="pan"/></g>'
        f'<rect width="{MAP_WIDTH}" height="{height}" stroke="#98adb8" fill="none" pointer-events="none"/>'
        + axes(city)
        + label(132, height + 24, CREDIT, MUTED, 13, 500)
        + label(MAP_WIDTH, height + 24, "WGS84", MUTED, 14, 600, "end")
        + "</g>"
    )


def badge(x, y, positions, previous, height):
    """Don't displace colocated agents. Find free space for labels only."""
    choices = [(0, -31), (0, 31), (-39, 0), (39, 0), (-39, -25), (39, -25), (-39, 25), (39, 25)]

    def score(shift):
        cx, cy = x + shift[0], y + shift[1]
        outside = not (18 <= cx <= MAP_WIDTH - 18 and 11 <= cy <= height - 11)
        collisions = sum(abs(cx - a) < 34 and abs(cy - b) < 26 for a, b in positions + previous)
        return 10 * outside + collisions

    offset = min(choices, key=score)
    previous.append((x + offset[0], y + offset[1]))
    return offset


def glyph(index, x, y, offset):
    c = FLEET[index]
    tx, ty = offset
    icon = (
        '<path d="M-7 -7L7 7 M-7 7L7 -7" stroke="white" stroke-width="2.5"/>'
        + "".join(
            dot((a, b), 3.2, c, 'stroke="white" stroke-width="1.8"') for a in (-7, 7) for b in (-7, 7)
        )
        + dot((0, 0), 4, "white")
        if index < 2
        else '<path d="M-7 -1L-5 -7H5L7 -1V6H-7Z" fill="white"/>'
        f'<path d="M-5 -1L-4 -5H4L5 -1Z" fill="{c}"/>' + dot((-4, 3), 1.7, c) + dot((4, 3), 1.7, c)
    )
    pin = (
        dot((0, 0), 14, c, 'stroke="white" stroke-width="2.7"')
        if index < 2
        else (box(-15, -15, 30, 30, "white", 6) + box(-12.5, -12.5, 25, 25, c, 4))
    )
    name = ("机" if index < 2 else "车") + str(index % 2 + 1)
    return (
        f'<g transform="translate({x:.2f} {y:.2f})">'
        + '<g class="marker">'
        + pin
        + icon
        + box(tx - 17, ty - 9, 34, 19, c, 5)
        + label(tx, ty + 5, name, "white", 13, 700, "middle")
        + "</g></g>"
    )


def moment(data, t):
    """Only measured links are drawn. A car follows complete directed edges between decisions."""
    frames = data["frames"]
    frame = frames[t]
    points = frame.get("points", data["points"])
    city = data["city"]
    positions = [xy(city, p) for p in frame["pos"]]
    parts = ['<g class="sites" stroke="white" stroke-width="1.1">']
    for p, remaining in zip(points, frame["load"], strict=True):
        parts.append(
            dot(xy(city, p), round(2.7 + 3.2 * remaining / 2000, 1), "#006d63" if remaining else "#8da29f")
        )
    parts.append('</g><g class="paths">')
    for a, color in enumerate(FLEET):
        recent = frames[max(0, t - 22 + int(a >= 2)) : t + 1]
        trail = [g["pos"][a] for g in recent] if a < 2 else [p for g in recent for p in g["paths"][a - 2]]
        if len(trail) > 1:
            projected = [xy(city, p) for p in trail]
            parts += [route(projected, "#ffffffcf", 6.1), route(projected, color, 3.4)]
    parts.append('</g><g class="links">')
    for a, b, _ in frame["links"]:
        parts.append(route([positions[a], xy(city, points[b])], FLEET[a], 2.2, 'stroke-dasharray="2 4"'))
    parts.append('</g><g class="relay">')
    for a, b in enumerate(frame["relay"]):
        pts = [positions[a], positions[2 + b]]
        parts += [route(pts, "#ffffffce", 4.4), route(pts, INK, 2.3, 'stroke-dasharray="8 5"')]
    parts.append("</g>")
    labels = []
    for i, (x, y) in enumerate(positions):
        offset = badge(x, y, positions, labels, dimensions(city)[0])
        parts.append(glyph(i, x, y, offset))
    return "".join(parts)


def panel(data, t):
    f = data["frames"][t]
    metrics = data["metrics"]
    outputs = [
        box(0, 0, 365, 172, INK, 14),
        label(22, 34, "累计采集率", "#def4f0", 17, 600),
        label(343, 34, f"第 {t} 步  /  {10 * t} 秒", "#def4f0", 16, 600, "end"),
        label(21, 94, f"{f['collection']:.2%}", "white", 49, 700),
        plot([frame["collection"] for frame in data["frames"]], (23, 112, 318, 38), 1, "#7fe8ce"),
        box(23 + 318 * t / (len(data["frames"]) - 1), 109, 1.8, 45, "white"),
        label(0, 214, "空地中继分配", INK, 20, 700),
        label(363, 213, "当步采集 / Mbit", MUTED, 15, 500, "end"),
    ]
    for i, c in enumerate(FLEET):
        y = 253 + i * 40
        title = AGENTS[i]
        if i < 2 and t:
            title += f"  →  车 {f['relay'][i] + 1}"
        outputs += [
            dot((9, y - 5), 6, c),
            label(26, y, title, INK, 17, 600),
            label(363, y, f"{f['sent'][i]:,.1f}", c, 18, 700, "end"),
        ]
    outputs += [
        box(0, 396, 365, 1, "#bfd0d7"),
        label(0, 433, "全局能效", MUTED, 16, 500),
        label(363, 433, "Jain 公平指数", MUTED, 16, 500, "end"),
        label(0, 476, f"{metrics['efficiency']:.3f}", INK, 35, 700),
        label(363, 476, f"{metrics['jain']:.3f}", INK, 35, 700, "end"),
        label(0, 512, "终局采集率", MUTED, 16),
        label(363, 512, f"{metrics['collection']:.2%}", INK, 17, 700, "end"),
        box(0, 536, 365, 1, "#bfd0d7"),
        dot((7, 569), 6, TEAL),
        label(25, 575, "剩余需求", INK, 16),
        dot((207, 569), 4, "#8da29f"),
        label(225, 575, "已采完", INK, 16),
        route([(2, 608), (34, 608)], INK, 2.4, 'stroke-dasharray="7 4"'),
        label(45, 614, "中继分配", INK, 16),
    ]
    if data["has_links"]:
        outputs += [
            route([(202, 608), (234, 608)], FLEET[0], 2.5, 'stroke-dasharray="2 4"'),
            label(245, 614, "成功采集", INK, 16),
        ]
    return "".join(outputs)


def preview(data):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 750" width="1240" height="750" font-family="{FONT}">'
        f"<title>双机双车 · {NAMES[data['city']]}</title>"
        + box(0, 0, 1240, 750, PAPER)
        + label(20, 43, NAMES[data["city"]], INK, 29, 700)
        + label(1210, 41, "h/i-MADRL   /   双机双车   /   100 个聚类点", TEAL, 19, 700, "end")
        + '<g transform="translate(0 56)">'
        + map_frame(data, basemap(data), moment(data, START), 0)
        + "</g>"
        + '<g transform="translate(853 94)">'
        + panel(data, START)
        + "</g></svg>"
    )


def page(traces, mode, *, published=False):
    """Embed all data and graphics. The comparison view synchronizes both cameras."""
    data = next(iter(traces.values()))
    city = data["city"]
    nsites = len(data["points"])
    site_type = "位移动用户" if "points" in data["frames"][0] else "个聚类点"
    count = len(data["frames"])
    if not all(x["city"] == city and len(x["frames"]) == count for x in traces.values()):
        raise ValueError("Time and location must match")
    graphic = basemap(data)
    cards = []
    for idx in range(1 if published else 2):
        base = f'<g id="geography">{graphic}</g>' if idx == 0 else '<use href="#geography"/>'
        body = map_frame(data, base, "", idx)
        controls = (
            ""
            if published
            else '<div class="policy"><select aria-label="策略"></select><output></output></div>'
        )
        extra = (
            f'<svg xmlns="http://www.w3.org/2000/svg" class="stats" viewBox="0 0 390 692" font-family="{FONT}"><g class="metrics" transform="translate(3 38)"></g></svg>'
            if published
            else ""
        )
        cards.append(
            f'<article class="{"single" if published else "compare"}">{controls}'
            f'<svg xmlns="http://www.w3.org/2000/svg" class="map" viewBox="0 0 842 692" font-family="{FONT}">'
            + body
            + "</svg>"
            + extra
            + "</article>"
        )
    overlays = {}
    for name, trial in traces.items():
        overlays[name] = [
            [
                moment(trial, i),
                panel(trial, i)
                if published
                else f"采集率 {f['collection']:.2%} · 本步 {sum(f['sent']):,.1f} Mbit · 终局能效 {trial['metrics']['efficiency']:.3f}",
            ]
            for i, f in enumerate(trial["frames"])
        ]
    details = data if published else None
    protocol = {"legacy": "非竞争中继", "exclusive": "独占中继", "shared": "均分带宽"}[mode]
    footer = (
        f'<button id="save">导出轨迹 JSON</button><small>种子 {data["seed"]} · 权重 SHA-256 {data["sha256"]}</small>'
        if published
        else "<small>同步视图 · 路段取自训练有向图 · 历史存档缺少逐点事件时仅绘制中继分配</small>"
    )
    page = Path(__file__).with_name("campus.html").read_text()
    values = {
        "CAMPUS": NAMES[city],
        "DETAILS": f"{city.upper()} · 2 机 2 车 · {nsites} {site_type} · {escape(protocol)}",
        "CARDS": "".join(cards),
        "START": str(START),
        "END": str(count - 1),
        "FOOTER": footer,
        "RECORD": encode(details),
        "PARTS": encode(overlays),
        "BBOX": encode(data["geo"]["bounds"]),
        "WIDTH": str(MAP_WIDTH),
    }
    for name, value in values.items():
        page = page.replace("@@" + name + "@@", value)
    return page
