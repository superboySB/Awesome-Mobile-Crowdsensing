# hi-MADRL · 双机双车的校园协作

[播放本任务的录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json)

车辆依据真实有向路网选择下一个路口。飞机在空中采集数据，经最近的车辆用 NOMA 中继。团队要兼顾采集量、失败链路、公平性与耗电。

[![hi-MADRL · 双机双车的校园协作的实测轨迹与指标](showcase/preview.svg)](showcase/replay.html)

[下载离线回放](showcase/replay.html) · [逐步数据](showcase/trace.json) · [训练和评测全流程](docs/reproduce.md)

图为 NCSU 固定点测试的第 54 步，使用[新增能效训练项的策略](experiments/hi/NCSU/gain/best.npz)。菱形为飞机，方块为车辆。黑色虚线表示中继分配，彩色虚线表示真实上传。道路 © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)。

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

[录屏清单](showcase/recording.json)记录模型、轨迹、网页和视频的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，再将新页面录制到 `runs/movie/`。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-hi-madrl --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
```
