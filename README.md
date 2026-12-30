# MADRL-PosVCS · 两层楼的周期指纹采集

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

两层平面图沿用 Site 2 的原始栅格。可同时跟踪车辆、采集点和乘梯事件。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

五辆车从同一处出发，在两层楼的 390 个采集点上执行两轮巡检。每轮 125 步，第二轮开始时需求刷新。增加明确的乘梯代价和周期首访奖励后，在 128 个配对测试局上，**平均乘梯次数由 50.38 降到 5.71，指纹采集率由 99.02% 升到 99.30%**。

[![五辆车在 F3 与 F4 两层楼的巡检、乘梯和需求刷新](showcase/replay.gif)](showcase/replay.mp4)

[交互回放](showcase/replay.html)　·　[逐帧数据](showcase/trace.json)　·　[校验清单](showcase/manifest.json)　·　[原实验与复现细节](docs/reproduce.md)

第 0 局在[第 125 步](showcase/preview.svg)进行第一期结算。F3 的 198 个点全部采完，F4 还有 7 个红点存在剩余需求。整局两期中，新版 `trained` 乘梯 7 次，采集率 98.64%，原版 `reference` 乘梯 30 次，采集率 99.36%。这个预定测试局的单局采集率排序与 128 局均值相反。

## 在两层楼上追踪一次换层

下载并打开[离线 HTML](showcase/replay.html)。选择新版策略，点击「首期结算」查看第 125 步，再点击「+1」查看新需求。点击「下一次乘梯」跳到第 139 步，此时 4 号车从 F4 经 E6 回到 F3。切换到原版策略可以在同一时刻对照。两幅图支持同步拖动、滚轮缩放和图层开关，悬停采集点可查看编号和余量。

- 浅蓝轮廓提取自 [BIT-MCS 发布的 Site 2 楼层标注图](https://github.com/BIT-MCS/MADRL-PosVCS/tree/fea053a5547d99daa9673b7c22e0a7c8c79e6d9f/prepare_data/output/mod_floorplan/site2)。比例尺用原图栅格，1 格为 10 像素。浅色细线是同层合法移动，紫色虚线是每层 7 条手工跨接。两层同号电梯对应同一组换层动作。
- 彩线连接每步的车辆位置，换层时断开。当步彩环对应实际采集事件，采集在出发层完成。每个车号右侧的数值为当步采集量，同一节点重合的车以数量标记。
- [图构造](indoor/data.py)遵循上游合法动作表，未附加墙体碰撞检测。[楼层轮廓](indoor/layout.py)仅用于定位，仿真轨迹不能直接用于机器人导航。

## 复算第 0 局

在仓库根目录执行以下命令。验证已提交的回放无需联网下载数据。重建时使用 CPU Docker，发布的 HTML 可下载后在本地浏览器直接打开。拖动时间轴、单步或播放均无需联网。GitHub 的 HTML 文件页只展示源文。

```bash
git switch jax-madrl-posvcs
./mcs-docker build
./mcs-docker -m mcs.verify
./replay-task
./mcs-docker -m pytest -p no:cacheprovider -q indoor/tests
```

`./replay-task` 自动执行 `./posvcs fetch`，首次从 [MADRL-PosVCS 的固定提交](https://github.com/BIT-MCS/MADRL-PosVCS/tree/fea053a5547d99daa9673b7c22e0a7c8c79e6d9f)下载两张楼层标注图和两份 GP 预测。每次加载校验四份 SHA-256。解析器只读取受限字面值并验证形状，不执行 pickle 指令，不提取 AP 身份。源文件只落在本地 `runs/data/`。

脚本重新执行[新策略](release/indoor/balanced/best.npz)和[参考策略](release/indoor/full/best.npz)，输出可指定目录，默认 `runs/replay-check/`。打开 `replay.html`，第 125 步显示第一期结算，第 126 步为新一期。独立 `trace.json` 记录初始状态和后续 250 步的节点、合法动作、车辆与目标的采集分配以及累计乘梯数。校验器核对两份模型、文件散列、期内供给、单车容量和两期累计量。

## 减少无效换层

[环境](indoor/env.py)保留公开图上的 1,041 个节点、28 个候选动作及手工连接。每车每步最多取 175 单位指纹。动作 25 和 26 乘梯，每次只耗一个时间步。原来的乘梯补贴与冷却期无法限制空转。新方案保持部署环境不变，在[训练](indoor/train.py)加入两项可关闭的信号。

- 第一次有效访问一个点时奖励 0.22，每周期每点最多一次。多辆车在同一步竞争同一点时，按原环境的逐车处理顺序只计给第一辆车。用散射最小值计算归属，忽略无效占位编号。
- 每次实际选择合法乘梯动作扣 0.12。PPO 熵系数调为 0.007，VIME 探索系数调为 0.015。保留原有逐点乘子、图巡航先验、乘梯补贴和合法动作掩码。训练奖励不参与下表的采集率计算。

## 留出需求上的实际表现

初始需求来自每个目标的可用 AP 数。首期在标称量上加离散扰动，次期恢复标称量。下表用种子 709811 的 128 局，方法之间共用初始需求和动作采样噪声。遗漏率是每个目标每期均等计权的未访比例，双期访问为两个周期都到过的目标比例。

|策略|采集率 ↑|遗漏率 ↓|双期访问 ↑|平均乘梯 ↓|
|---|---:|---:|---:|---:|
|随机合法动作|15.09%|88.92%|6.47%|5.13|
|局部贪心|31.51%|76.17%|16.40%|5.84|
|图巡航|92.00%|15.76%|74.74%|5.19|
|原版 MAPPO 采样|99.02%|2.71%|95.21%|50.38|
|新版最大概率动作|99.28%|2.30%|96.39%|5.94|
|新版 MAPPO 采样|99.30%|2.23%|96.37%|5.71|

相对原版，采样策略的每局乘梯次数减少 44.66 ± 2.28，采集率提高 0.274 ± 0.030 个百分点，遗漏率下降 0.489 ± 0.068 个百分点。误差为配对标准误，未估计重训方差。F4 访问率仍低于 F3，分别为 95.49% 与 99.99%。静态楼层图和 GP 预测共用，未模拟排队、等待与真实机器人避障，不能从这些结果直接推算实地耗时。

[逐局记录](release/indoor/revised/episodes.csv) · [噪声和固定需求汇总](release/indoor/revised/results.json) · [验证曲线](release/indoor/revised/training.svg) · [训练配置与权重](release/indoor/balanced)

```bash
./posvcs fetch
./posvcs eval --model release/indoor/balanced/best.npz \
  --alternative release/indoor/full/best.npz --out runs/updated
```

## 从零训练

```bash
./posvcs fetch
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./posvcs train --out runs/balanced --updates 6000 \
  --lr .00075 --coverage .22 --ride-cost .12 --vime .015 --entropy .007 \
  --selection-ride .0003 --every 80
./posvcs eval --model runs/balanced/best.npz \
  --alternative release/indoor/full/best.npz --out runs/retrained
```

种子 99，6,000 轮 × 16 局 × 250 步，共 **2,400 万团队步**。每 80 轮用独立验证种子 12345 的 32 局按“采集率 − 遗漏率 − 0.0003 × 乘梯次数”选模。第 5,920 轮验证最优。训练在 RTX PRO 5000 72GB 上完成，评测使用 CPU。没有 GPU 时可忽略 GPU 构建和环境变量。训练、评测目录需为新路径。旧版对照的训练量、验证标准和探索系数也不同，因此这里比较的是整套方案。详细动作规则和原版消融见[初版实验](docs/reproduce.md)。

本分支保留共用 Docker 镜像、数值工具和历史代码。通用空地协同训练、数据说明及其录制请看 [jax 主分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-madrl-posvcs --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
