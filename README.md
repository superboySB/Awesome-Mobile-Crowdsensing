# hi-MADRL · 双机双车的校园协作

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

NCSU 和 Purdue 使用各自的有向校园路网。可隐藏底图，单看车辆路径和空地中继。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

车辆依据真实有向路网选择下一个路口。飞机在空中采集数据，经最近的车辆用 NOMA 中继。团队要兼顾采集量、失败链路、公平性与耗电。

[![双机双车沿 NCSU 校园协作采集，按时隙更新中继分配](showcase/replay.gif)](showcase/replay.mp4)

[下载离线回放](showcase/replay.html) · [逐步数据](showcase/trace.json) · [训练和评测全流程](docs/reproduce.md)

回放展示北卡罗来纳州立大学（NCSU）的固定点测试，使用[新增能效训练项的策略](experiments/hi/NCSU/gain/best.npz)。蓝紫色无人机和橙红色车辆留下最近 22 步的轨迹。深色虚线连接无人机与分配的中继车，彩色短虚线连接本步成功上传的需求点与采集设备。右侧分别显示当步采集量和整局结果。

下载 HTML 后可离线拖动地图、滚轮缩放、逐层开关底图与训练路网，并导出全程坐标和事件。地图采用 WGS84 经纬度标注，北朝上、东朝右。底图来自 [OpenFreeMap](https://openfreemap.org/) · © [OpenMapTiles](https://openmaptiles.org/) · © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)。

**回放沿用上游的非竞争中继假设。** 100 个时隙中有 80 个时隙两机共用一辆车，双方都能使用完整带宽。在同一组 128 局 NCSU 固定点 CPU 评测中，原协议平均能效为 8.284，同车均分带宽后为 4.444，改成一机一车后为 7.288。查看[逐步案例、两校四组配对结果与复算方法](docs/reproduce.md#中继带宽敏感性)。

## 在 Docker 中复算回放

需要 Git 和可用的 Docker。直接下载 HTML 在浏览器打开即可离线播放，拖动时间轴可以检查每一步。以下命令从已发布的权重实际运行策略，默认使用 CPU。首次重建会通过容器下载并校验固定版本的上游输入。已有缓存时直接校验复用。

```bash
git clone --single-branch -b jax-hi-madrl https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./replay-task
./mcs-docker -m mcs.verify
./mcs-docker -m pytest -q -p no:cacheprovider tests_hi
```

默认输出在 `runs/replay-check/`。可用 `./replay-task 目录` 指定其他位置，同名的 `replay.html`、`trace.json`、`preview.svg` 会被覆盖。`mcs.verify` 校验本任务发布权重的 SHA-256、事件与指标、网页和预览。`./mcs-docker -m mcs.verify --infer` 还会重新推理并严格比较整条轨迹。不同处理器的浮点差异可能影响决策。

## 对照两校的移动实验

完成上面的数据准备后，下面的命令用两校各自的权重和用户轨迹生成 `runs/moving-NCSU/replay.html` 与 `runs/moving-purdue/replay.html`。在左右两栏选择策略即可同步比较，例如对比长训策略 `gain` 与贪心策略 `greedy`。省略 `--moving` 并换用新目录可评测固定需求点。

```bash
for city in NCSU purdue; do
  ./mcs-docker -m hi test --city "$city" --moving --out "runs/moving-$city" \
    --policies "gain=experiments/hi/$city/gain/best.npz"
  ./mcs-docker -m hi.view "runs/moving-$city"
done
```

[上游坐标转换](https://github.com/BIT-MCS/hi-MADRL/blob/dc07fcf6691cec271c7db9b0311433de70756a22/source_code/src/envs/roadmap_env/roadmap_utils.py#L14-L51)以校园西北角为原点，第一维向南、第二维向东。[坐标模块](hi/maps.py)复用上游的地理边界与米制跨度，直接做双向换算，省去 MovingPandas 运行时依赖。车辆仍在上游有向图上选路口。每 10 秒记录一次仿真终点和通信事件，[回放](hi/view.py)用 GraphML 边长求两端间的有向最短路，按道路折线连接。底图与历史路网的版本可能不同，底图仅用于定位，折线也不代表实测 GPS 采样。

## 重新训练

以下命令接在上面的数据准备之后。GPU 训练需要已有 NVIDIA 容器运行时。每次训练和评测使用新目录。

```bash
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./mcs-docker -m hi train --city NCSU \
  --updates 2400 --team-gain 0.025 --out runs/NCSU/gain
./mcs-docker -m hi test --city NCSU --moving --out runs/NCSU/moving \
  --policies full=experiments/hi/NCSU/full/best.npz gain=runs/NCSU/gain/best.npz
./mcs-docker -m hi.view runs/NCSU/moving
```

两校新增训练 3,072 万团队步。在 [NCSU 移动实验](experiments/hi/NCSU/gain/moving/results.json)中，128 局平均能效从 **6.08** 升至 **8.22**。[Purdue 固定点](experiments/hi/purdue/gain/static/results.json)从 10.41 升至 11.67。NCSU 固定点和 Purdue 移动实验下降，详见[四组配对结果](docs/reproduce.md)。

本分支保留 JAX 基座源码和历史实验脚本。通用模型、录制和基座说明见 [jax 主分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-hi-madrl --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
