# freshMCS · 双机多天线接收与信息年龄

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

场景使用 1.6 千米见方的局部坐标，公开数据没有经纬度边界。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

两架无人机要在 250 个时隙内轮流照顾 256 个传感器。每步 20 秒，飞得越远，留给多天线接收的时间越少。航迹图上的橙色点标出超过 30 步没有收到更新的传感器。

[![两机接收传感器更新，面板跟踪数据包、重复更新和信息年龄](showcase/replay.gif)](showcase/replay.mp4)

[下载离线回放](showcase/replay.html) · [逐步数据](showcase/trace.json) · [训练和评测全流程](docs/reproduce.md)

在两架机都从训练范围以外起飞的 **128 组配对测试** 中，循环 IQN 的平均信息年龄为 **14.13 步**，旧模型为 14.30，贪心为 21.58。新模型每机比旧模型多耗 7.19 kJ。地图与障碍未变。图中展示中心起飞的实际一局，平均年龄为 13.96 步。[外圈逐局数据](experiments/fresh/outer/starts.csv) · [训练曲线数据](experiments/fresh/terminal/validation.csv)

## 在 Docker 中复算回放

需要 Git 和可用的 Docker。直接下载 HTML 在浏览器打开即可离线播放，拖动时间轴可以检查每一步。以下命令从已发布的权重实际运行策略，默认使用 CPU。场景输入与许可随分支提交，重建回放不需要下载数据。

```bash
git clone --single-branch -b jax-drl-freshmcs https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./replay-task
./mcs-docker -m mcs.verify
./mcs-docker -m pytest -q -p no:cacheprovider tests_fresh
```

默认输出在 `runs/replay-check/`。可用 `./replay-task 目录` 指定其他位置，同名的 `replay.html`、`trace.json`、`preview.svg` 会被覆盖。`mcs.verify` 校验本任务发布权重的 SHA-256、事件与指标、网页和预览。`./mcs-docker -m mcs.verify --infer` 还会重新推理并严格比较整条轨迹。不同处理器的浮点差异可能影响决策。

## 重新训练

以下命令接在上面的数据准备之后。GPU 训练需要已有 NVIDIA 容器运行时。每次训练和评测使用新目录。

```bash
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./mcs-docker -m fresh fit --rounds 4000 --seed 73 \
  --age-cost 0.015 --out runs/terminal
./mcs-docker -m fresh test --checkpoint runs/terminal/best.npz \
  --out runs/eval-terminal-cpu --replay
./mcs-docker -m fresh.ring runs/terminal/best.npz runs/outer
```

这次训练在终局处理、分位数采样和持续积压的代价上作了调整，运行 3,200 万团队时隙。`runs/eval-terminal-cpu/replay.html` 展示新训练的模型，`./replay-task` 始终使用随分支发布的权重。`fresh.ring` 检查训练、验证、测试起点的重合度，再用训练从未覆盖的起点与旧模型配对比较。

本分支保留 JAX 基座源码和历史实验脚本。通用模型、录制和基座说明见 [jax 主分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-drl-freshmcs --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
