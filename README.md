# AttConvLSTM · 从四帧跨格流量预测未来 75 秒

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

旧金山流量图按真实边界配准。可开关底图，对照同一格的实测、预测和误差。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

每 15 秒统计跨越 32 × 32 网格边界的人数。每次只输入四帧历史，递归预测接下来五帧的流入和流出。在旧金山时间留出测试中，新的注意力模型将未经校准的五步 RMSE 从 **0.45437 降到 0.43107**。下图汇总验证集选定模型的 16 次连续首步预测。

[![旧金山连续 16 个时隙的实测流量、模型预测和误差](showcase/replay.gif)](showcase/replay.mp4)

[交互回放](showcase/replay.html)　·　[逐帧数据](showcase/trace.json)　·　[校验清单](showcase/manifest.json)　·　[原实验与复现细节](docs/reproduce.md)

回放将上一时隙、模型预测、实测和误差叠在同一张旧金山街道底图上。深绿表示流量较大，橙色表示预测过高，蓝色表示预测不足。可以切换流入和流出，隐藏底图，或将指针移到任一格，同时查看四幅图的对应数值。地图上的 RMSE 仅针对所选通道，下方五步 RMSE 同时计入流入、流出，并以保持末帧不变作为对照。

底图北向上，范围从西南角 (−122.4620, 37.7441) 到东北角 (−122.3829, 37.8137)。[跨格计数](flow/model.py)已经将最北一行存入第 0 行，显示时直接按行绘制。地图只用于定位，不参与预测。离线地图来源为 [OpenFreeMap](https://openfreemap.org/) · [© OpenMapTiles](https://openmaptiles.org/) · [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright)。[地图范围与哈希](mcs/maps/index.json)随仓库提供。

## 重新计算回放

在仓库根目录执行以下命令。验证已提交的回放无需联网下载数据。重建时使用 CPU Docker，发布的 HTML 可下载后在本地浏览器直接打开。拖动时间轴、单步或播放均无需联网。GitHub 的 HTML 文件页只展示源文。

```bash
git switch jax-attconvlstm
./mcs-docker build
./mcs-docker -m mcs.verify
./replay-task
./mcs-docker -m pytest -p no:cacheprovider -q tests_flow
```

`./replay-task` 用[第 300 次更新的权重](experiments/flow/adaptive/best.npz)重新计算 16 个连续测试窗口，默认在 `runs/replay-check/` 输出 `replay.html`、`trace.json`、`preview.svg` 和校验清单。也可将新目录作为唯一参数传入。每帧记录最后一张历史图、第一步预测与实测、五步误差和注意力权重。显示值保留六位小数，误差按原始精度计算。校验包括相邻窗口连续性、实测流入流出守恒、注意力归一化和首步误差重算。

## 为什么增加历史统计

[原项目](https://github.com/BIT-MCS/AttConvLSTM/tree/63c633fae40c8f7523d71fff26a2e565b22aecf7)没有发布入口需要的完整 HDF5 数据。这里由仓库自带的旧金山与 KAIST 位置序列计算流量。每个城市 120 个时隙按时间分成 72、24、24，再分别构造 64、16、16 个滑窗。相邻窗共享部分观测与标签，不能当作独立日期。两城生成方式与论文数据不同，预测性能也未计入无人机调度得分。

以前的非负解码器直接跨城时高估了 KAIST 的稀疏流量。新版保留 ConvLSTM、Luong 注意力与自回归解码，在每个未来时隙独立混合长期均值、四步均值、末帧以及三种统计的反向通道。卷积分支学习有界的正负修正，再用平滑非负函数得到流量。训练每个窗口的长期均值只使用目标之前的历史，同时对均值、输入和标签做相同的随机镜像与轴交换。评测使用目标城市前 72 帧的均值，因此 KAIST 属于本地历史适配，神经网络参数只在旧金山训练。

第二个版本 `density` 根据本格历史活跃度限制修正幅度，并减少零值附近的平滑偏差。两种配置各跑 12,000 次更新，每批 16 个窗口，共 384,000 次窗口采样，使用种子 31、AdamW 和初始学习率 0.002 的余弦衰减。每 100 次完整验证一次。普通自适应模型第 300 次的验证 RMSE 为 0.44033，密度版第 200 次为 0.44099，回放取验证误差较小的配置。两组长训后期均未超过早期最优。

|模型或基线|旧金山 RMSE ↓|KAIST RMSE ↓|
|---|---:|---:|
|保持末帧|0.61312|0.13746|
|训练段均值|0.43624|0.09970|
|旧注意力模型|0.45437|0.26343|
|自适应模型|0.43107|0.12887|
|密度版|0.43062|0.09829|
|仅线性校准|0.43053|0.09190|
|自适应模型加校准|0.43055|0.09189|
|密度版加校准|0.43035|0.09193|

校准器对各个预测步拟合一组岭回归系数，额外使用本城市的 16 个验证窗。线性基线不使用神经网络输出。校准后的差距很小，验证选中的网络在 KAIST 上单独使用仍落后于训练段均值。当前短序列不足以证明跨城市稳定优势。

[自适应模型与日志](experiments/flow/adaptive) · [密度版与日志](experiments/flow/density) · [原版指标](docs/reproduce.md)

## 重现两座城市的全部预测

```bash
for model in adaptive density; do
  for city in sf kaist; do
    ./mcs-docker -m flow test --adaptive-checkpoint "experiments/flow/$model" \
      --city "$city" --out "runs/$model-$city"
    ./mcs-docker -m flow.view "runs/$model-$city"
  done
done
```

各目录的 `metrics.json` 包含逐步误差、MAE 和非空格 RMSE，`test.npz` 保存完整五步预测与校准参数，`index.html` 可逐窗口切换预测步。输出中的 `attention` 对应传入的模型，`calibrated` 包含验证集校准，`last-hidden` 为归档的无注意力对照。

## 从零训练

```bash
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./mcs-docker -m flow train --steps 12000 --adaptive --out runs/adaptive
BACKEND=gpu GPU=0 ./mcs-docker -m flow train --steps 12000 --adaptive --density --out runs/density
./mcs-docker -m flow test --city sf --adaptive-checkpoint runs/adaptive --out runs/retrained
```

实际训练使用 RTX PRO 5000 72GB，CPU 镜像做评测。GPU 需要已有 NVIDIA 容器支持。使用 CPU 时可略去 GPU 镜像构建及环境变量。各输出目录应为新路径。

本分支保留共用 Docker 镜像、数值工具和历史代码。通用空地协同训练、数据说明及其录制请看 [jax 主分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-attconvlstm --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
