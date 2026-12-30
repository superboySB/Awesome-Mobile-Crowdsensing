# 旧金山有向街道图

[回到首页](../README.md) · [构图脚本](../datasets/Sanfrancisco/build_streets.py) · [源街段快照](../datasets/Sanfrancisco/streets.csv.gz) · [仿真路网](../datasets/Sanfrancisco/streets.npz) · [路网测试](../tests_jax/test_sf_roads.py)

`--city sf --road` 将地面车的合法动作限制在旧金山市公共工程局的街道中心线上，保留单向通行。无人机仍按原有飞行规则和禁飞区运行。关闭 `--road` 时，街道只提供地图背景。先前的 SF 自由移动模型可直接推理，切换为路网约束后属于迁移测试。

## 在 Docker 中复算

在 [jax 分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)根目录用 Bash 执行。示例依赖该分支的旧金山权重。镜像构建完成后，下列命令均可断网运行。场景不用在线地图服务。

```bash
export BACKEND=cpu
./mcs-docker build
./mcs-docker datasets/Sanfrancisco/build_streets.py --out runs/geosf/rebuilt
cmp datasets/Sanfrancisco/streets.npz runs/geosf/rebuilt/streets.npz
./mcs-docker -m mcs inspect --city sf --road
./mcs-docker -m mcs inspect --city sf --road --legacy-grid
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax/test_data.py \
  tests_jax/test_sf_roads.py tests_jax/test_scenario.py tests_jax/test_world.py
./mcs-docker -m mcs eval --city sf --road --drones 4 --cars 4 \
  --pd --charging --radio scheduled --count 8 --seed 341 \
  --policies greedy PG8=release/sf/pg8/31/best.npz --out runs/geosf/check
```

最后一条是 8 局运行检查。查看 `runs/geosf/check/episodes.csv` 和 `summary.json` 可核对逐局结果及模型哈希。添加 `--replay` 可生成首局回放。这里的补能站沿用模拟器布点，真实数据仅用于道路。

以下例子检查 01ST ST 的一个单向街段，市政编号为 100000。节点 0 到 1 的最短路径长 69.74 米。反向行驶要绕 9 条有向边，共 545.58 米。

```bash
./mcs-docker -c '
import numpy as np
from mcs.data import load_scene, route
m = load_scene("sf")
for a, b in [(0, 1), (1, 0)]:
    path = route(m, a, b)
    meters = np.linalg.norm(np.diff(m.nodes[path], axis=0), axis=1).sum()
    print(path, round(float(meters), 2))
old = load_scene("sf", legacy_grid=True)
print(len(m.nodes), len(old.nodes))
'
```

命令行的 `--legacy-grid` 对应 Python 中的 `legacy_grid=True`，保留 3,894 个节点的旧合成四邻域网格。默认路网的拓扑、编号与距离均不同，复查旧网格上的路径时应显式选择旧版本。

## 来源与更新

道路来源为 City and County of San Francisco 的 [Streets – Active and Retired](https://data.sf.gov/d/3psu-pn9h)，标识符 `3psu-pn9h`。数据来自 Department of Public Works Basemap。该数据集的[市政元数据](https://data.sf.gov/api/views/3psu-pn9h.json)和[美国政府目录](https://catalog.data.gov/dataset/streets-active-and-retired)均标明 [Open Data Commons PDDL 1.0](https://opendatacommons.org/licenses/pddl/1-0/)。按该许可随仓库再分发筛选后的街段及派生图。许可说明仅适用于这些道路数据。

快照的 `data_as_of` 日期为 2026-12-29。市政库每日刷新，构图脚本按街段 CNN 排序、保留八个字段，剔除刷新时间等与几何无关的列。用下面的联网容器可核对现行数据。若源数据已经变化，脚本列出新的摘要并停止，复现历史实验请继续使用上面的归档快照。命令只写 `runs/geosf/online`。

```bash
mkdir -p runs/geosf
docker run --rm --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp:exec,size=512m \
  -v "$PWD:/work:ro" -v "$PWD/runs/geosf:/output" -w /work \
  --entrypoint python mcs-jax:cpu datasets/Sanfrancisco/build_streets.py \
  --download --out /output/online
cmp datasets/Sanfrancisco/streets.csv.gz runs/geosf/online/streets.csv.gz
cmp datasets/Sanfrancisco/streets.npz runs/geosf/online/streets.npz
```

|内容|SHA-256|
|---|---|
|按 CNN 排序的解压 CSV| `c062ee0a116861b1bafec3c1200e6e4d86fb58f5e5d13c1e4c2201eb6592f685` |
|仓库中的 `streets.csv.gz`| `e12e56edc8e38268176eb9d8ca70f1c84e7957f3ce786c2f47c17ce2f000aca9` |
|仓库中的 `streets.npz`| `68f3931cc972719235285afbbcf1c4023f554692eda8e8dfd608f0c586bc9a3d` |

## 构图与边界

1. 从 16,378 条在役记录中保留 `layer=STREETS`、`classcode` 为 2 至 5、整条折线位于场景边界内的 6,739 条街段。排除了步行专道、纸面规划路、私人道路、停车区、快速路及匝道等。不保留穿越场景边界的部分街段。
2. DataSF 的 `line` 按 WGS84 经度、纬度读取，西南角为 (−122.4620, 37.7441)，东北角为 (−122.3829, 37.8137)。与原模拟器回放一样，两轴分别线性映射到向东 6,951 米、向北 7,734 米的平面，单位沿用旧场景。未重写原轨迹的 `x_distance` 和 `y_distance`。对 [CSV](../datasets/Sanfrancisco/ground_trajs.csv) 全部 64,856 行按经纬度重投影，与现有米制坐标的欧氏偏差中位数为 13.59 米，最大 20.53 米。轨迹时间为 2018 年，街道快照为 2026 年，两者并非同期测量。
3. 只按 `f_node_cnn`、`t_node_cnn` 共享路口。相同编号的端点采用首次出现的坐标，后续差异超过 0.25 米就报错。Hardie Pl 的双向段 6673000 的折线与起止编号相反，依据 Kearny St 的路口 24723000 对调折线顺序。坐标相同而编号不同的路口不自动合并。按 `oneway` 将 F 解释为起点至终点，T 为终点至起点，B 为双向。
4. 折线以 2 米容差做 Douglas–Peucker 简化，各段等长细分至不超过 120 米，沿用 15 秒、8 米每秒的车行限制。每步沿一条相邻边运动或原地等候。转弯、短街段及细分点均占用一个动作时隙。交通信号、车道、动态封路和特定路口禁转尚未建模。
5. 在有向稀疏邻接图上保留最大强连通分量，避免随机出车后陷入边界上的单向死路。最终有 9,037 个节点，其中 4,085 个保留市政路口编号，其余为折线或细分点。共 18,776 条有向边，其中 4,582 条没有直接反向边。单个节点至多有 6 个出口，均能映射到现有八个移动动作。运行时只读取节点、边与地图范围，按需构造九列动作表，A* 按边长搜索，不创建全对距离矩阵。
