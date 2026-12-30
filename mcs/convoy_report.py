"""Report every held-out setting and contrast, without selecting methods on test scores."""

import csv
import json


def result_table(out, data, metrics):
    means = data["means"]
    lines = [
        "# 多机多车逐项对照",
        "",
        (
            f"每种设置使用 {data['count']} 局，测试种子 {data['seed']}。"
            "点击场景名查看逐局数据。响应率越高越好，等待时间包含未响应的请求。"
            "AoI 和等待均以 15 秒的时隙为单位。最后一列是每局结束时耗尽电量的设备数均值。"
        ),
        "",
        (
            "具体方法、初始电量与选模流程见[多机多车实验](../../docs/convoy.md)。"
            "Relay 和 Mixed 对三个训练种子取均值，Relay73 单列同种子比较。"
            "其他模型均使用一个训练种子。切换场景时请求数、任务负载或布车可能改变。"
        ),
        "",
        "[完整统计 JSON](convoy.json) · [汇总 CSV](convoy.csv) · [配对差值](#配对差值)",
        "",
    ]
    with (out / "convoy.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case", "model", *metrics], lineterminator="\n")
        writer.writeheader()
        for case, methods in means.items():
            folder = f"convoy-{case}"
            reach = json.loads((out / folder / "reach.json").read_text())["reachable"]
            lines.extend(
                [
                    f"### [{case}]({folder}/episodes.csv)",
                    "",
                    (
                        f"[几何可达上限]({folder}/reach.json)为 {reach:.2%}。"
                        f"[环境、模型和设备]({folder}/summary.json)"
                    ),
                    "",
                    "|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for model, m in methods.items():
                writer.writerow(dict(case=case, model=model, **m))
                lines.append(
                    f"|{model}|{m['response']:.2%}|{m['delay']:.2f}|{m['aoi']:.2f}|"
                    f"{m['energy']:.1f}|{m['recharged']:.1f}|{m['depleted']:.2f}|"
                )
            lines.append("")
    lines.extend(
        [
            "## 配对差值",
            "",
            (
                "各项差值均为右侧减左侧。前两列的斜线分隔场景与模型。响应率以百分点计，"
                "括号内为 95% 配对重抽样区间。区间只覆盖测试场景的抽样差异。"
            ),
            "",
            "|基准|对照|响应率变化|等待变化|AoI 变化|用电变化 kJ|",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for pair in data["contrasts"]:
        delta = pair["mean_delta"]
        lo, hi = pair["paired_scenario_ci95"]["response"]
        lines.append(
            f"|{' / '.join(pair['from'])}|{' / '.join(pair['to'])}|"
            f"{delta['response'] * 100:+.2f} ({lo * 100:+.2f}, {hi * 100:+.2f})|"
            f"{delta['delay']:+.2f}|{delta['aoi']:+.2f}|{delta['energy']:+.1f}|"
        )
    (out / "convoy.md").write_text("\n".join(lines) + "\n")


def chart(out, data):
    """Side-by-side percentage plots share a zero origin across both interventions."""
    cases = [
        ("4 UAVs + 4 cars", "4d4c-nearest", "4d4c-relay"),
        ("6 UAVs + 3 cars", "6d3c-nearest", "6d3c-relay"),
        ("8 UAVs + 8 cars", "8d8c-nearest", "8d8c-relay"),
        ("5 UAVs + 2 cars", "5d2c-nearest", "5d2c-relay"),
        ("Road closure 1", "closure1-prior", "closure1-coverage"),
        ("Road closure 2", "closure2-prior", "closure2-coverage"),
        ("Road closure 3", "closure3-prior", "closure3-coverage"),
        ("220 kJ battery", "220kj-plain", "220kj-reserve"),
        ("160 kJ battery", "160kj-plain", "160kj-reserve"),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="696" viewBox="0 0 1100 696">',
        '<rect width="1100" height="696" rx="16" fill="#f5f8f8"/>',
        '<g font-family="DejaVu Sans,sans-serif" font-size="15" fill="#193044">',
    ]

    def text(x, y, value, attrs=""):
        svg.append(f'<text x="{x}" y="{y}" {attrs}>{value}</text>')

    text(32, 42, "Emergency response   /   KAIST", 'font-size="24" font-weight="bold"')
    text(32, 70, f"{data['count']} paired scenarios per condition   ·   120 slots   ·   8 subchannels")
    text(713, 44, "●  Reference", 'font-size="17" fill="#925622"')
    text(883, 44, "●  Intervention", 'font-size="17" fill="#006959"')
    for k, label in enumerate(["Response (%)", "Wait (slots)", "AoI (slots)", "Energy (kJ)"]):
        x = 212 + k * 224
        text(x, 112, label, 'font-weight="bold"')
    for index, (name, start, end) in enumerate(cases):
        y = 148 + index * 53
        if index in (4, 7):
            svg.append(f'<path d="M30 {y - 26}h1040" stroke="#b6c6d3"/>')
        text(32, y + 6, name)
        a, b = data["means"][start], data["means"][end]
        pair = (a["Relay" if index >= 7 else "Field"], b["Relay"])
        for col, field in enumerate(("response", "delay", "aoi", "energy")):
            x = 212 + col * 224
            maximum = max(m[field] for group in data["means"].values() for m in group.values())
            maximum = 1 if col == 0 else maximum * 1.02
            for m, offset, color in zip(pair, (-8, 10), ("#ae672b", "#057665"), strict=True):
                length = m[field] / maximum * 133
                svg.append(
                    f'<rect x="{x}" y="{y + offset - 5}" width="{length:.2f}" height="10" rx="2" fill="{color}"/>'
                )
                value = (
                    f"{100 * m[field]:.1f}"
                    if col == 0
                    else f"{m[field]:.0f}"
                    if col == 3
                    else f"{m[field]:.2f}"
                )
                text(x + 141, y + offset + 5, value, f'fill="{color}"')
    text(32, 626, "Fleet trials compare Field and Relay.  Closure trials also change vehicle staging.")
    text(
        32,
        653,
        "Battery trials compare the same Relay actors with reserve control off and on.  Wait includes unanswered calls.",
    )
    svg.append("</g></svg>")
    (out / "convoy.svg").write_text("\n".join(svg) + "\n")
