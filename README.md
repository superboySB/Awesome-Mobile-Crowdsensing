# UCS · 三机 FIFO 采集与时限控制

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

[旧金山地图录屏](showcase/sf/replay.mp4) · [切换地理参照和局部坐标](showcase/sf/replay.html)。北京保留原始局部图。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

三架无人机在北京和旧金山的固定点位之间调度。每个 20 秒时隙同时用于飞行和收包，连续超过 2,000 秒未服务的队列会增加惩罚。

[![北京测试局的三机采集轨迹、收包进度和超时队列](showcase/replay.gif)](showcase/replay.mp4)

[下载离线回放](showcase/replay.html) · [逐步数据](showcase/trace.json) · [训练和评测全流程](docs/reproduce.md)

北京回放使用测试样本 0。[第 156 步](showcase/preview.svg)展示一次传输。红点是超时队列，虚线是这一步成功传输的链路。使用 [截止期感知 GTrXL 权重](release/deadline/bj/best.npz) 的 CPU 配对测试中，北京主分数由 29.51 降至 **28.68**，旧金山由 31.26 降至 **30.23**。两城每种策略各 128 局，主分数越低越好。旧金山超时率略有上升。

## 旧金山的地图参照和局部仿真坐标

[![旧金山的归一化地理参照、三机航迹、收包量和超时队列](showcase/sf/replay.gif)](showcase/sf/replay.mp4)

[旧金山录屏 MP4](showcase/sf/replay.mp4) · [下载旧金山交互回放](showcase/sf/replay.html) · [逐帧数据](showcase/sf/trace.json) · [旧金山权重](release/deadline/sf/best.npz) · [配对测试逐局结果](release/deadline/sf/episodes.csv)

[旧金山标准起点第 0 局的第 164 步](showcase/sf/preview.svg)可以查看一次调度结果。3 架无人机本步成功传输 104 包，还有 18 个队列超时。这一局最终加权 AoI-bar 为 **28.85**，收包率为 **93.45%**。时间轴保留初始状态和全部 240 步。下载 HTML 离线打开，可拖动平移、滚轮缩放、切换禁飞区与采集图层。用坐标系下拉菜单比较同一时刻的两种视图。

- **UCS 局部等比坐标**保持[上游仿真配置](https://github.com/BIT-MCS/DRL-UCS-AoI-Threshold/blob/ca57bb8b50c417a14634fad6aaf992cf07aa5ab2/DRL_UCS_AoI/adept/env/env_ucs/util/Sanfrancisco/env_config.py)的 6,680 × 4,491 米，原点在左下，Y 向上。飞行、避障、无线速率和 FIFO 服务均使用这个空间。核查距离请切到此视图。
- **旧金山归一化地理参照**采用[项目旧版地理窗口](datasets/Sanfrancisco/env_config.py#L41-L70)，西南角 (−122.4620°, 37.7441°)，东北角 (−122.3829°, 37.8137°)。按[静态点位约定](mcs/data.py)将 X、Y 分别除以场景宽高，水平从西向东、垂直从北向南映射到底图。底图范围约 6,951 × 7,734 米，长宽比与仿真不同。比例尺和经纬度只描述底图。

**地理参照没有实测 GPS 精度。** [251 个归一化点位](datasets/Sanfrancisco/poi_location.npy)与固定版本 UCS 数据逐字节相同，[旧配置](datasets/Sanfrancisco/old_env_config.py)也保留原场景大小。它们没有给出点位的逐点经纬度。个别点会映射到水面，紫色区域仅表示仿真障碍。北京源数据缺少可核实的经纬度范围，继续使用原局部坐标。两城由 NumPy 读取到达表与固定点位，JAX 逐步推理，[回放](ucs/sf.py)用 SVG 绘制轨迹并嵌入 [OpenFreeMap 底图](mcs/maps/index.json)，无需 MovingPandas 或在线地图服务。

## 在 Docker 中复算回放

需要 Git 和可用的 Docker。直接下载 HTML 在浏览器打开即可离线播放，拖动时间轴可以检查每一步。以下命令从已发布的权重实际运行策略，默认使用 CPU。首次重建会通过容器下载并校验固定版本的上游输入。已有缓存时直接校验复用。

```bash
git clone --single-branch -b jax-drl-ucs-aoi-threshold https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./replay-task
./mcs-docker -m mcs.verify
./replay-task --city sf
./mcs-docker -m mcs.verify --city sf --infer
./mcs-docker -m pytest -q -p no:cacheprovider ucs/tests
```

默认北京输出在 `runs/replay-check/`，旧金山输出在 `runs/replay-sf/`。可在 `./replay-task` 或 `./replay-task --city sf` 之后追加输出目录，同名的 `replay.html`、`trace.json`、`preview.svg` 会被覆盖。`mcs.verify` 校验对应城市发布权重的 SHA-256、事件与指标、网页和预览。`--infer` 还会重新推理并严格比较整条轨迹。不同处理器的浮点差异可能影响决策。

## 重新训练

以下命令接在上面的数据准备之后。GPU 训练需要已有 NVIDIA 容器运行时。每次训练和评测使用新目录。

```bash
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./threshold train --city bj --deadline --updates 19200 \
  --lr 0.00018 --out runs/bj-deadline
./threshold eval --city bj --deadline \
  --model runs/bj-deadline/best.npz --out runs/eval-bj
```

两城合计新训练 4,915.2 万团队步。北京训练后期出现策略退化，发布的是验证集最优权重。查看[北京逐轮记录](release/deadline/bj/curve.csv)和[旧金山逐轮记录](release/deadline/sf/curve.csv)，以及复现说明中的控件、消融和原始超参对照。

本分支保留 JAX 基座源码和历史实验脚本。通用模型、录制和基座说明见 [jax 主分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-drl-ucs-aoi-threshold --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
scripts/record.sh preview showcase/sf runs/preview-sf
```
