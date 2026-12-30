# DRL-SIM · 十辆车如何分配有限电量

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

这里的图是车辆间的社交关系，策略选择贡献与激励。输入没有 GPS 轨迹。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

每局发布 64 个任务。十辆车独立选择贡献量，按比例分账，并从社交网络获得额外收益。动图展示按剩余轮次调整贡献的 IPPO 策略。[同局对照图](showcase/preview.svg)另列逐车单轮最佳应对。每一列对应一个任务，颜色越深贡献越多。

[![IPPO 下十辆车的逐轮贡献、收益和剩余能量](showcase/replay.gif)](showcase/replay.mp4)

[交互回放](showcase/replay.html)　·　[逐帧数据](showcase/trace.json)　·　[校验清单](showcase/manifest.json)　·　[原实验与复现细节](docs/reproduce.md)

[上游公开简化环境](https://github.com/BIT-MCS/DRL-SIM/tree/da97faa607aebbd87ce544d3087139ed7e26c350)只定义贡献博弈。交互界面可切换策略、逐轮查看真实贡献、分账、耗电、社交奖励、个人效用和轮末电量。车辆位置和无人机航迹不参与这一任务。

## 复算公开回放

在仓库根目录执行以下命令。验证已提交的回放无需联网下载数据。重建时使用 CPU Docker，发布的 HTML 可下载后在本地浏览器直接打开。拖动时间轴、单步或播放均无需联网。GitHub 的 HTML 文件页只展示源文。

```bash
git switch jax-drl-sim
./mcs-docker build
./mcs-docker -m mcs.verify
./replay-task
./mcs-docker -m pytest -p no:cacheprovider -q tests_jax/test_drl_sim.py
```

`./replay-task` 重新加载[第 8,700 步权重](experiments/drl-sim/paced/best.npz)执行测试种子 350471 的第 0 局。输出默认为 `runs/replay-check/`，可传入新目录。离线打开 `replay.html`，旁边的 `trace.json` 含实际逐轮数值、成本、社交矩阵和模型散列。校验器核对这 64 轮任务、明细收益和能量递推，再检查 HTML 嵌入数据与独立轨迹是否一致。

## 把任务质量与电量消耗放在一起看

单轮最佳应对假设其他车辆重复上一轮的贡献，容易在前半局过快耗电。原版 IPPO 观测上一轮各车贡献、自身单位成本、剩余电量和当前预算。它没有显式的剩余时间输入。新版 `--pacing 1` 保留这些内容，再增加三项已知信息。

- 还剩的轮次占全局的比例，包含本轮。
- 电量剩余比例减去轮次剩余比例。负值表示消耗快于匀速分配。
- `预算 − 16`。预算只有四档，与四个质量系数一一对应，模型不需要未来任务序列。

[每车独立的策略与 Q 网络](drl_sim/ppo.py)用双层 128 单元 ReLU，动作档位为 0 至 5，实际贡献取动作乘 0.2 与电量约束的较小值。首轮各车 50 单位电量。选择训练与对照都沿用质量奖励 `0.5 × (质量系数 − 30) × 贡献`，额外奖励只参与训练。按 128 局验证集的“车辆效用 + 0.5 × 发布方效用 / 10”选模，种子 80317。两组均以训练种子 1、学习率 0.00022 跑 9,000 次更新，每次 16 局，共 **921.6 万轮、9,216 万次车辆决策**。每 150 次验证。对照模型选中第 7,950 次。

## 相同 1,024 组测试任务下的取舍

|策略|车辆效用，每车每轮|发布方效用，每轮|完成率|
|---|---:|---:|---:|
|单轮最佳应对|0.22423|16.566|61.40%|
|原版 IPPO|0.85177|15.309|99.84%|
|原先 3,000 步质量奖励版|0.85853|17.567|99.99%|
|9,000 步对照组|0.84613|17.995|100.00%|
|9,000 步时间感知，策略采样|0.83272|19.342|100.00%|
|同一时间感知模型，最大概率动作|0.83236|19.353|100.00%|

相对同预算对照组，时间感知策略采样的发布方效用提高约 **1.347**，每车每轮的个人效用降低 **0.01341**。单看完成率无法判断这种取舍，因为任意非微小的贡献就满足任务完成条件。真实车辆效用只计算分账扣除耗电成本再加社交收益。发布方按当轮质量系数乘总贡献再减预算。测试只覆盖固定社交图下的一组训练种子，不能据此推断所有用户都受益。

[全部策略汇总](experiments/drl-sim/revised/summary.json) · [逐局记录](experiments/drl-sim/revised/episodes.csv) · [分轮剩余电量](experiments/drl-sim/revised/energy.csv) · [验证与测试图表](experiments/drl-sim/revised/results.svg)

```bash
p=experiments/drl-sim
./mcs-docker -m drl_sim eval --run "$p/paced" --out runs/revised \
  --compare control="$p/control" quality="$p/quality" base="$p/seed1"
```

输出表中 `ippo` 表示主模型按分布采样，`mode` 为同模型的最大概率动作。`control`、`quality`、`base` 依次对应同预算对照、此前的质量版和原版。

## 从零训练两个长程模型

```bash
BACKEND=gpu ./mcs-docker build
for model in paced control; do
  pacing=0
  if [[ $model == paced ]]; then pacing=1; fi
  BACKEND=gpu GPU=0 ./mcs-docker -m drl_sim train --out "runs/$model" \
    --updates 9000 --every 150 --quality-bonus .5 --lr .00022 --pacing "$pacing"
done
./mcs-docker -m drl_sim eval --run runs/paced --out runs/retrained \
  --compare control=runs/control
```

本次在 RTX PRO 5000 72GB 上训练，CPU Docker 评测。使用现有 NVIDIA 容器支持即可选择 GPU。若用 CPU，去掉 GPU 构建命令和训练前的环境变量。训练目录需为新路径，恢复时沿用相同参数加 `--resume`。原成本表、关系矩阵、空轮奖惩、Q 裁剪修复、原版与 E-R 图实验详见[复现说明](docs/reproduce.md)。

本分支保留共用 Docker 镜像、数值工具和历史代码。通用空地协同训练、数据说明及其录制请看 [jax 主分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-drl-sim --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
