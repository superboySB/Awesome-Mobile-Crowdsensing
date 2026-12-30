# 人机协同采集 · FD-MAPPO 与 Cubic Map

[播放本任务的录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json)

六架无人机和移动行人共享校园内的采集任务。无人机要记住尚未完成的区域，绕开建筑，并及时前往充电站。

[![人机协同采集 · FD-MAPPO 与 Cubic Map的实测轨迹与指标](showcase/preview.svg)](showcase/replay.html)

[下载离线回放](showcase/replay.html) · [逐步数据](showcase/trace.json) · [训练和评测全流程](docs/reproduce.md)

图为 [KAIST 目标熵模型](release/capped/KAIST/best.npz)第 0 局第 38 步。六色线条是无人机轨迹，绿色空心点表示行人成功采集，加号标出充电站。128 局配对 CPU 复测中，KAIST 采集率由 49.56% 升至 **52.49%**，每局最终否决从 42.38 降至 **33.92**。

## 在 Docker 中复算回放

需要 Git 和可用的 Docker。直接下载 HTML 在浏览器打开即可离线播放，拖动时间轴可以检查每一步。以下命令从已发布的权重实际运行策略，默认使用 CPU。首次重建会通过容器下载并校验固定版本的上游输入。已有缓存时直接校验复用。

```bash
git clone --single-branch -b jax-human-drone-sc https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./replay-task
./mcs-docker -m mcs.verify
./mcs-docker -m pytest -q -p no:cacheprovider cubic/tests
```

默认输出在 `runs/replay-check/`。可用 `./replay-task 目录` 指定其他位置，同名的 `replay.html`、`trace.json`、`preview.svg` 会被覆盖。`mcs.verify` 校验本任务发布权重的 SHA-256、事件与指标、网页和预览。`./mcs-docker -m mcs.verify --infer` 还会重新推理并严格比较整条轨迹。不同处理器的浮点差异可能影响决策。

## 重新训练

以下命令接在上面的数据准备之后。GPU 训练需要已有 NVIDIA 容器运行时。每次训练和评测使用新目录。

```bash
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./human-drone train --city KAIST --updates 6000 \
  --flight-scale 0.42 --preflight-cost 0.75 --steer-loss 0.04 \
  --entropy-target 1.55 --out runs/KAIST-capped
./human-drone eval --local-check --city KAIST \
  --model runs/KAIST-capped/best.npz --out runs/eval-cap-cpu
```

两城三个训练组共 3,520 万团队步。[NCSU](release/steer/NCSU/paired.json) 采集率从 31.02% 升至 32.19%，最终否决从 12.51 降至 5.44。即使经过训练，策略仍频繁依赖局部调整。查看[相同需求、相同动作噪声的配对实验](docs/reproduce.md)核对启用和关闭航前检查的差异。

本分支保留 JAX 基座源码和历史实验脚本。通用模型、录制和基座说明见 [jax 主分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页和视频的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，再将新页面录制到 `runs/movie/`。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-human-drone-sc --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
```
