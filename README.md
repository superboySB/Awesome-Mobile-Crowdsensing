# UCS · 三机 FIFO 采集与时限控制

[播放本任务的录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json)

三架无人机在北京和旧金山的固定点位之间调度。每个 20 秒时隙同时用于飞行和收包，连续超过 2,000 秒未服务的队列会增加惩罚。

[![UCS · 三机 FIFO 采集与时限控制的实测轨迹与指标](showcase/preview.svg)](showcase/replay.html)

[下载离线回放](showcase/replay.html) · [逐步数据](showcase/trace.json) · [训练和评测全流程](docs/reproduce.md)

图为北京测试样本 0 的第 156 步。红点是超时队列，虚线是这一步成功传输的链路。使用 [截止期感知 GTrXL 权重](release/deadline/bj/best.npz) 的 CPU 配对测试中，北京主分数由 29.51 降至 **28.68**，旧金山由 31.26 降至 **30.23**。两城每种策略各 128 局，主分数越低越好。旧金山超时率略有上升。

## 在 Docker 中复算回放

需要 Git 和可用的 Docker。直接下载 HTML 在浏览器打开即可离线播放，拖动时间轴可以检查每一步。以下命令从已发布的权重实际运行策略，默认使用 CPU。首次重建会通过容器下载并校验固定版本的上游输入。已有缓存时直接校验复用。

```bash
git clone --single-branch -b jax-drl-ucs-aoi-threshold https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./replay-task
./mcs-docker -m mcs.verify
./mcs-docker -m pytest -q -p no:cacheprovider ucs/tests
```

默认输出在 `runs/replay-check/`。可用 `./replay-task 目录` 指定其他位置，同名的 `replay.html`、`trace.json`、`preview.svg` 会被覆盖。`mcs.verify` 校验本任务发布权重的 SHA-256、事件与指标、网页和预览。`./mcs-docker -m mcs.verify --infer` 还会重新推理并严格比较整条轨迹。不同处理器的浮点差异可能影响决策。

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

[录屏清单](showcase/recording.json)记录模型、轨迹、网页和视频的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，再将新页面录制到 `runs/movie/`。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-drl-ucs-aoi-threshold --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
```
