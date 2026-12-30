"""Vector overview generated solely from the recorded trajectory."""

from html import escape

from .task import COLORS


def svg(trace):
    frames = trace["frames"]
    stats = trace["metrics"]
    first, second, background = COLORS
    horizon = len(frames) - 1
    ink, muted = "#152736", "#516571"
    parts = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="570" viewBox="0 0 1120 570" '
            'font-family="system-ui, sans-serif" role="img">'
        ),
        "<title>" + escape(trace["algorithm"]) + " • measured trajectory</title>",
    ]
    add = parts.append

    def rect(x, y, width, height, fill, radius=0):
        add(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{fill}" rx="{radius}"/>'
        )

    def text(x, y, body, size=15, color=ink, weight=500):
        add(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">'
            + escape(str(body))
            + "</text>"
        )

    def line(series, x, y, w, h, high, color):
        points = " ".join(
            f"{x + w * t / horizon:.2f},{y - h * float(v) / high:.2f}"
            for t, v in enumerate(series)
        )
        add(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.7" stroke-linejoin="round"/>'
        )

    rect(0, 0, 1120, 570, background, 18)
    text(32, 47, trace["title"], 27, first, 730)
    text(472, 44, "FLIGHT RECORD    /    " + trace["map"], 16, muted, 650)
    rect(30, 72, 448, 448, "#fff", 6)
    for i in range(1, 16):
        add(
            f'<path d="M{30 + 28 * i} 72v448M30 {72 + 28 * i}h448" stroke="#e9eef2" stroke-width=".8"/>'
        )
    for x, y, w, h in trace["walls"]:
        rect(30 + 28 * x, 520 - 28 * (y + h), 28 * w, 28 * h, "#a3b3bc", 2)
    for x, y, amount in trace["sites"]:
        add(
            f'<circle cx="{30 + 28 * x:.2f}" cy="{520 - 28 * y:.2f}" r="{1.35 + 2.1 * amount:.2f}" fill="#3f5263"/>'
        )
    for x, y in trace["stations"]:
        add(
            f'<circle cx="{30 + 28 * x:.2f}" cy="{520 - 28 * y:.2f}" r="{28 * trace["radius"]:.2f}" '
            'fill="#f7cb59" fill-opacity=".26" stroke="#a47c17" stroke-width="1.3"/>'
        )
        text(30 + 28 * x - 5, 520 - 28 * y + 6, "+", 20, "#8e6610", 800)
    for idx, color in enumerate((first, second)):
        x = [30 + 28 * f["pos"][idx][0] for f in frames]
        y = [520 - 28 * f["pos"][idx][1] for f in frames]
        points = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y))
        add(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.9" '
            'stroke-opacity=".73" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        # Each value is a recorded point. No easing or proxy trajectory.
        add(
            f'<circle cx="{x[-1]:.2f}" cy="{y[-1]:.2f}" r="7" stroke="#fff" stroke-width="2" fill="{color}">'
        )
        for axis, values in (("cx", x), ("cy", y)):
            raw = ";".join(f"{v:.2f}" for v in values[::2])
            add(
                f'<animate attributeName="{axis}" values="{raw}" calcMode="discrete" '
                'dur="22s" repeatCount="indefinite"/>'
            )
        add("</circle>")
    text(30, 546, "UAV 1", 14, first, 750)
    text(114, 546, "UAV 2", 14, second, 750)
    text(218, 546, f"{len(trace['sites'])} sites    /    {horizon} steps", 14, muted)
    text(516, 101, trace["algorithm"], 24, ink, 730)
    for col, (name, value) in enumerate(
        (
            ("Collected", f"{stats['collection']:.2%}"),
            ("Efficiency", f"{stats['efficiency']:.5f}"),
            ("Fairness", f"{stats['fairness']:.4f}"),
        )
    ):
        x = 516 + 190 * col
        text(x, 151, name, 15, muted)
        text(x, 188, value, 29, first if col == 1 else ink, 680)
    text(516, 235, "Cumulative collection", 16, ink, 650)
    for y in (254, 292, 330):
        rect(516, y, 554, 1, "#c2d1d9")
    line([f["metrics"]["collection"] for f in frames], 516, 330, 554, 76, 1, first)
    text(516, 351, "0", 12, muted)
    text(1030, 351, str(horizon), 12, muted)
    text(
        516,
        389,
        "CNN input    /    step 100    /    fine and wide scales",
        16,
        ink,
        650,
    )
    for i in range(4):
        name = "fine" if i % 2 == 0 else "wide"
        plane = frames[100][name][i // 2]
        text(
            514 + 142 * i,
            443,
            str(i // 2 + 1) + (" ×1" if i % 2 == 0 else " ×2"),
            12,
            muted,
        )
        for k, v in enumerate(plane):
            color = "#dce2ea" if v < 1e-5 else (first if i < 2 else second)
            rect(550 + 142 * i + 9 * (k // 9), 470 - 9 * (k % 9), 8, 8, color)
    text(
        516,
        526,
        f"Seed {trace['seed']}   /   checkpoint {trace['selected']}   /   SHA-256 {trace['sha256'][:12]}",
        14,
        muted,
    )
    return "\n".join([*parts, "</svg>"]) + "\n"
