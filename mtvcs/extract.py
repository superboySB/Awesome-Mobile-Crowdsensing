"""Extract configuration literals without executing the upstream Python sources."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

SHA = "780e0b41d3fff54c8fa5ea0335979b3f1ec1f225"
ROOT = f"https://raw.githubusercontent.com/BIT-MCS/DRL-MTVCS/{SHA}/mcs_envs/env_setting/"


class Fractions(ast.NodeTransformer):
    def visit_BinOp(self, node):
        if not isinstance(node.op, ast.Div):
            raise TypeError("Only constant fractions expected")
        return ast.Constant(ast.literal_eval(node.left) / ast.literal_eval(node.right))


def load(raw):
    tree = Fractions().visit(ast.parse(raw))
    node = next(
        s.value
        for s in ast.walk(tree)
        if isinstance(s, ast.Assign)
        and isinstance(s.targets[0], ast.Attribute)
        and s.targets[0].attr == "V"
    )
    return {ast.literal_eval(k): ast.literal_eval(v) for k, v in zip(node.keys, node.values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    data = {}
    for i in range(1, 21):
        path = f"env_setting_{i}.py"
        if args.source:
            raw = (args.source / path).read_bytes()
        else:
            with urlopen(ROOT + path, timeout=30) as f:
                raw = f.read()
        data[i] = {"sha256": hashlib.sha256(raw).hexdigest(), **load(raw)}
    out = Path("runs/tasks.json")
    out.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
