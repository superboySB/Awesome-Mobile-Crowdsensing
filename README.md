# DRL-DisasterVC · 三架无人机如何适应不同的楼体遮挡

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

三维回放将 KAIST 校园地图铺在地面，支持旋转视角和隐藏模拟楼体。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

三机在四个高度层飞行，从 96 个点回收数据。**KAIST 点位来自本仓库，楼体和无线环境为替代实验**。[上游公开代码](https://github.com/BIT-MCS/DRL-DisasterVC/tree/6291eea53e28b32995e098ba9d15446fcd6ee261)未提供原始 DisasterSim。以下数字只能用于比较这套模拟器内的算法。

[![三机在 KAIST 上空四层空域飞行，多地形 IMPALA 与 Frontier 同步对照](showcase/replay.gif)](showcase/replay.mp4)

[交互回放](showcase/replay.html)　·　[逐帧数据](showcase/trace.json)　·　[校验清单](showcase/manifest.json)　·　[原实验与复现细节](docs/reproduce.md)

预览中的三色线为三架飞机实际飞过的路径。红点大小表示当前剩余数据的比例。交互回放按每 15 秒一个时隙更新点位、余量和公平指数，可旋转视角。左右场景共用同一组初始负载与信道阴影。

回放可旋转视角，独立开关校园底图、道路和模拟楼体。校园瓦片与 KAIST 的 12 × 12 网格共用东、北坐标，机旁显示 45、90、135 或 180 米。路网只供定位，飞行约束取自模型的占用体素。图上楼高和无线遮挡由实验生成，不能用于推断校园建筑实况。

## 先复算这一局

在仓库根目录执行以下命令。验证已提交的回放无需联网下载数据。重建时使用 CPU Docker，发布的 HTML 可下载后在本地浏览器直接打开。拖动时间轴、单步或播放均无需联网。GitHub 的 HTML 文件页只展示源文。

```bash
git switch jax-drl-disastervc
./mcs-docker build
./mcs-docker -m mcs.verify
./replay-task
./mcs-docker -m pytest -p no:cacheprovider -q tests_jax/test_disastervc.py
```

`./replay-task` 使用[第 2,940 块权重](experiments/disastervc/terrain/best.npz)重新执行种子 345678 的第 0 局，输出 `runs/replay-check/{replay.html,trace.json,preview.svg,manifest.json}`。也可传入新的输出目录。记录包含初始状态和 80 个时隙的动作、三维位置、电量、各点剩余数据和累计未解码量。`mcs.verify` 复核模型和文件散列、网页内嵌轨迹、动作位移、楼体、余量与最终加权能效。

## 为什么重训

旧模型在单一楼体布局上训练。换到编号 1021 的楼体后，加权能效从 10.711 降至 3.334。新版每个训练块以三分之一概率重放布局 21，其他块从 22 到 44 抽一个布局，同时切换障碍掩码和信噪比表。三维卷积、关系注意力和重复回放沿用 [IMPALA 训练器](disastervc/learn.py)。在策略的候选动作打分上增加可训练的线性项，初始权重为即时收益 1.6、可服务余量 0.2、机间距 0.6，输入按 [scene.py](disastervc/scene.py) 归一化。奖励和部署时的合法动作约束保持原样。

训练种子 1，每块 12 局 × 80 步，3,000 块共 288 万个团队时隙，时隙总数含提前结束后的屏蔽步。每块四段各使用三次，共 36,000 次更新。验证每 60 块进行一次，取布局 21 的平均能效和另三个验证布局 122、123、124 的平均能效各一半，均用种子 80317 的 32 局。[验证曲线](experiments/disastervc/terrain/validation.csv)最高分 12.1844 出现在第 2,940 块。新旧方案在布局、训练量和超参数上均有变化，未单独测出每项贡献。

## 同任务配对评估

能效单位为公平指数加权的 Mb/kJ。采集率按初始总数据量计算。每个布局均用 128 组配对需求与信道。

| 策略 | 布局 21 能效 | 采集率 | 布局 1021 能效 | 采集率 |
|---|---:|---:|---:|---:|
| Frontier | 2.972 | 28.58% | 1.843 | 22.75% |
| 基础 IMPALA | 7.568 | 45.11% | 4.211 | 32.29% |
| 原版单布局 | 10.711 | 55.26% | 3.334 | 28.76% |
| 多布局，最大概率动作 | 11.222 | 55.81% | 4.761 | 34.81% |
| 多布局，策略采样 | 10.985 | 53.99% | 8.138 | 45.79% |

已知布局中的采集率略降。切换楼体后策略采样表现更好，最大概率动作依然容易停滞。布局 1021 已被早期实验看过，因此又在 2021 至 2028 八个未参与开发的楼体布局上独立评测，每个布局 32 局，两模型共用每局随机数。新策略在八组的平均能效均高于旧策略，跨布局均值为 **12.836 对 7.650**。仍共用同一批 KAIST 点位，训练只有一个种子。

[两布局汇总](experiments/disastervc/generalization/summary.json) · [逐局明细](experiments/disastervc/generalization/episodes.csv) · [八布局汇总](experiments/disastervc/transfer/summary.json) · [八布局明细](experiments/disastervc/transfer/episodes.csv)

```bash
base=experiments/disastervc
./mcs-docker -m disastervc report runs/paired "$base/terrain" "$base/full" "$base/impala"
./mcs-docker -m disastervc.transfer runs/transfer "$base/terrain" "$base/full"
```

## 从零训练

```bash
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./mcs-docker -m disastervc train runs/terrain \
  --layouts 24 --gain-bias 1.6 --blocks 3000 --every 60 --lr .00048 --entropy .019
./mcs-docker -m disastervc report runs/retrained runs/terrain \
  experiments/disastervc/full experiments/disastervc/impala
```

实际训练使用 RTX PRO 5000 72GB，评估用 CPU 镜像。训练时需要已有 NVIDIA 容器支持，CPU 训练去掉环境变量即可。输出目录须为新路径，恢复时沿用相同参数并添加 `--resume`。详细的上游缺口、原始单布局训练与五个消融、数据损耗、能量和公平性公式见[初版复现记录](docs/reproduce.md)。

本分支保留共用 Docker 镜像、数值工具和历史代码。通用空地协同训练、数据说明及其录制请看 [jax 主分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-drl-disastervc --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
