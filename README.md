# eFresh · 双机采集与基站回传

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

场景使用 1 千米见方的局部坐标，基站和障碍沿用原始布局。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

无人机每步只有 60 秒。飞行、从传感器采集、向中央基站上传都占用这段时间。只有送达基站的数据才算交付。拖动回放，可以查看两架机逐步花了多少时间、向哪些点收包，以及基站累计收到了多少数据。

[![两架无人机在飞行、传感器采集和基站回传间分配时隙](showcase/replay.gif)](showcase/replay.mp4)

[下载离线回放](showcase/replay.html) · [逐步数据](showcase/trace.json) · [训练和评测全流程](docs/reproduce.md)

在 128 组相同数据量扰动上，新版循环 PPO 将交付率从 **99.26% 提至 100.00%**，平均每局碰撞从 1.40 次降至 0，能效从 6.716 提至 **6.828**。交付率保留两位小数。同样采用回传预留和航段缩短的贪心为 6.822，在首页的原图单局还略好于 PPO。主要收益来自控制器改造。[配对差与标准误](experiments/efresh/volume-eval/paired.json) · [三次训练和失败记录](docs/reproduce.md)

## 在 Docker 中复算回放

需要 Git 和可用的 Docker。直接下载 HTML 在浏览器打开即可离线播放，拖动时间轴可以检查每一步。以下命令从已发布的权重实际运行策略，默认使用 CPU。场景输入与许可随分支提交，重建回放不需要下载数据。

```bash
git clone --single-branch -b jax-drl-efresh https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./replay-task
./mcs-docker -m mcs.verify
./mcs-docker -m pytest -q -p no:cacheprovider tests_efresh
```

默认输出在 `runs/replay-check/`。可用 `./replay-task 目录` 指定其他位置，同名的 `replay.html`、`trace.json`、`preview.svg` 会被覆盖。`mcs.verify` 校验本任务发布权重的 SHA-256、事件与指标、网页和预览。`./mcs-docker -m mcs.verify --infer` 还会重新推理并严格比较整条轨迹。不同处理器的浮点差异可能影响决策。

## 重新训练

以下命令接在上面的数据准备之后。GPU 训练需要已有 NVIDIA 容器运行时。每次训练和评测使用新目录。

```bash
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./mcs-docker -m efresh train --guard --reserve --trim --saturate \
  --updates 1600 --out runs/volume
./mcs-docker -m efresh test --guard --reserve --trim --saturate \
  --checkpoint runs/volume/best.npz --out runs/volume-cpu
./mcs-docker -m efresh.show runs/volume/best.npz runs/my-policy
```

上述命令训练用满可行采集时间的版本，结果写入 `runs/volume-cpu/`，新策略的离线回放写入 `runs/my-policy/replay.html`。`./replay-task` 始终使用已发布的第 875 轮权重。三组试验总计训练 1.312 亿个团队步。保留了场景、奖励、各组验证曲线、模型与逐局数据。

本分支保留 JAX 基座源码和历史实验脚本。通用模型、录制和基座说明见 [jax 主分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-drl-efresh --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
