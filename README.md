# GCRL · 预测人群移动并规划无人机采集

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

在 NCSU 地图上核对实测人群、预测位置和两架飞机的覆盖范围。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

双图网络分别估计人群下一步位置和后续行动价值。两架飞机每 15 秒从 81 个联合动作中选择一个，覆盖到的用户才会刷新信息年龄。

[![NCSU 的移动用户、预测位置和两架飞机的覆盖范围](showcase/replay.gif)](showcase/replay.mp4)

[下载离线回放](showcase/replay.html) · [逐步数据](showcase/trace.json) · [训练和评测全流程](docs/reproduce.md)

回放从 [NCSU 第 0 个测试起点](experiments/gcrl/gated/ncsu/episodes.csv)开始。[第 18 步](showcase/preview.svg)展示预测与实测的差异。圈出预测位置，实心点标出实际位置。回放只用留出的 24 个时隙。本局时均年龄 **5.32 步**，单步贪心 **10.48 步**。

## 在地图上核对预测和采集

下载 HTML 后离线打开，用滚轮缩放、拖动平移或复位。指针位置显示经纬度。逐步播放时可以分别开关底图、人群、预测和无人机航迹图层，核对预测误差与覆盖情况。图中向东为右、向北为上。每帧按实际位置重新排序 33 人，保留该帧预测配对，省略个人编号和跨帧连线。

[上游地理配置](https://github.com/BIT-MCS/GCRL-min-AoI/blob/c44258f78d94bd73e0539745d4ff4f3d8ee55b75/configs/config.py#L39-L83)给出 NCSU 西南角 (−78.6988°, 35.7651°) 和东北角 (−78.6628°, 35.7896°)。[投影](gcrl/view.py)按约 3255 × 2718 米显示全域。策略仍使用 3600 × 2450 的角度格网，220 格的通信半径换成东西、南北距离不同，因此在地图上呈椭圆。测试逐行核对三个校区原始 CSV 的经纬度与网格，容许上游取整产生的一格误差。

[轨迹解析](gcrl/data.py)使用标准库 CSV 和 NumPy 按时间戳、用户号排列，拒绝重复、越界和缺帧数据。JAX 直接读取定长数组，回放用 SVG 叠加内嵌的 [OpenFreeMap 离线底图](mcs/maps/index.json)，无需 MovingPandas 或在线地图服务。道路和建筑仅提供位置参照，不参与策略决策。

还可下载早期全程 120 步的配对回放，在两幅地图上同步缩放和拖动。三个文件保留各自原有的实验记录，评测窗口与上方留出片段不同。

[NCSU](experiments/gcrl/ncsu/replay.html) · [KAIST](experiments/gcrl/kaist/replay.html) · [Purdue](experiments/gcrl/purdue/replay.html)

## 在 Docker 中复算回放

需要 Git 和可用的 Docker。直接下载 HTML 在浏览器打开即可离线播放，拖动时间轴可以检查每一步。以下命令从已发布的权重实际运行策略，默认使用 CPU。首次重建会通过容器下载并校验固定版本的上游输入。已有缓存时直接校验复用。

```bash
git clone --single-branch -b jax-gcrl-min-aoi https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./replay-task
./mcs-docker -m mcs.verify
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax/test_gcrl.py tests_jax/test_showcase.py
```

默认输出在 `runs/replay-check/`。可用 `./replay-task 目录` 指定其他位置，同名的 `replay.html`、`trace.json`、`preview.svg` 会被覆盖。`mcs.verify` 校验本任务发布权重的 SHA-256、事件与指标、网页和预览。`./mcs-docker -m mcs.verify --infer` 还会重新推理并严格比较整条轨迹。不同处理器的浮点差异可能影响决策。

## 重新训练

以下命令接在上面的数据准备之后。GPU 训练需要已有 NVIDIA 容器运行时。每次训练和评测使用新目录。

```bash
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./mcs-docker -m gcrl train ncsu runs/ncsu \
  --cycles 768 --robust-motion 0.035
./mcs-docker -m gcrl tune runs/ncsu
./mcs-docker -m gcrl report runs/ncsu runs/ncsu-report
```

NCSU、KAIST、Purdue 三城共新增 663,552 个训练时隙。NCSU 留出片段 64 个起点的平均年龄由 5.806 降至 **5.406**。同预算无网络搜索为 5.379，仍略胜完整模型。[三城对照与局限](docs/reproduce.md)记录了定位预测误差、消融与配对标准误。

本分支保留 JAX 基座源码和历史实验脚本。通用模型、录制和基座说明见 [jax 主分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-gcrl-min-aoi --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
