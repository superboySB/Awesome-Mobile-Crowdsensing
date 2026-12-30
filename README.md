# t-LocPred · Stockholm 下一活跃日的第一站

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

在 Stockholm 地图上按日期查看首站分布和预测误差。公开视图使用 8 × 8 汇总。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

查询日期和小时已知，输入来自此前的活跃日与签到记录。模型同时给出 64 × 64 兴趣区域排名和具体地点排名。**15,576 条留出查询的地点首选命中率为 22.72%**，历史频次为 17.48%。首选区域另计，命中率为 24.15%。

[![Stockholm 首站签到分布、模型预测与逐日误差](showcase/replay.gif)](showcase/replay.mp4)

[交互回放](showcase/replay.html)　·　[逐帧数据](showcase/trace.json)　·　[校验清单](showcase/manifest.json)　·　[原实验与复现细节](docs/reproduce.md)

回放按当地日期推进，仅展示 **8 × 8 大区汇总**。左图是首次签到次数，中图是模型将各区列为首选的次数，右图为首选次数减实测次数。蓝色越深表示次数越多，橙色为高估、绿色为低估。颜色以测试月内统一的对数刻度显示，零次留空。可独立切换街道底图与格内数字。曲线比较模型和频次基线的具体地点排名。未来位置未提供给车辆或无人机。

地图北向上，[聚合代码](loc/showcase.py)与[数据预处理](loc/data.py)使用同一组西南角 (17.8136, 59.2238) 和东北角 (18.3186, 59.4822)。街道图仅作地理参考，签到记录来自 2010 年。离线地图来源为 [OpenFreeMap](https://openfreemap.org/) · [© OpenMapTiles](https://openmaptiles.org/) · [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright)。[底图范围与哈希](mcs/maps/index.json)随仓库提供。

## 从公开签到重建回放

在仓库根目录执行以下命令。验证已提交的回放无需联网下载数据。重建时使用 CPU Docker，发布的 HTML 可下载后在本地浏览器直接打开。拖动时间轴、单步或播放均无需联网。GitHub 的 HTML 文件页只展示源文。

```bash
git switch jax-time-aware-location-prediction
./mcs-docker build
./mcs-docker -m mcs.verify
./replay-task
./mcs-docker -m pytest -p no:cacheprovider -q tests_loc
```

`./replay-task` 先调用 `./loc-fetch` 获取 [Stanford SNAP Gowalla](https://snap.stanford.edu/data/loc-gowalla.html) 的公开签到压缩包，约 105 MB。已有文件先做 SHA-256 核验。随后生成本地输入并载入[验证选中权重](experiments/location/calendar/best.npz)，逐批推理全部测试查询。默认输出 `runs/replay-check/`，也可指定其他目录。离线打开 `replay.html`。回放包含 22 帧，涵盖 2010 年 10 月 1 日至 23 日。最后一天只有六个查询，与前一天合并。每帧至少 65 个查询。网站文件、轨迹 JSON 和汇总均不发布用户、原始地点编号、单人历史或单条签到。

`mcs.verify` 检查模型与回放散列、HTML 内嵌记录、帧间日期顺序、热图总数和排名统计。汇总表中的平均倒数排名可直接由每帧 `reciprocal` 的和除以 15,576 得出。图中的 8 × 8 热图只用于展示，评测仍在原分辨率下进行。

## 时间信息怎样进入模型

[上游实现](https://github.com/BIT-MCS/Time-Aware-Location-Prediction/tree/1b5a6e476ba6e8e318203ddb6e9897cf128d75b6)没有附默认的 Weeplaces 训练集。这里使用其预处理配置支持的 Gowalla 数据。按 Europe/Stockholm 划分本地日，得到 339,026 条签到。以目标日期为界，2010 年 9 月前用于训练，9 月用于验证，10 月用于测试。分别有 76,487、19,042、15,576 条查询。必须有至少七个更早的活跃日。测试中可以使用已发生的更早日期，不能据此声称新用户冷启动效果。

原模型将最近七个活跃日当作连续的七步。它能读取查询小时，却无法区分昨天和一周前，也不区分活跃日的第一站与后续站点。新版 [数据处理](loc/data.py) 为每个历史活跃日保存首站及其日期，在产生查询后才将当天事件写回历史。[日历分支](loc/model.py) 针对每个历史首站学习一项非负权重，输入包括工作日或周末类型是否一致、星期是否相同、小时环形距离和自然日间隔。对应的历史首站证据同时影响区域图和地点排名。

- 区域分支仍使用分块 ConvLSTM。地点分支保留最近 50 次签到的时序模型、按网格地址读写的外部记忆和历史指针。
- 地点候选包括训练期最常见的 1,024 处和此前 50 次签到中出现的其他地点。首站特征只影响候选分数，不能给目标地点开设新候选。
- 平均倒数排名即 MRR。第一名记 1，第二名记 1/2，依此类推。目标不在候选中则记 0。地点候选覆盖只有 64.42%，这是当前测试设置下的召回上限。

## 重现评测

若未运行回放，先执行 `./loc-fetch`。以下命令在 CPU 容器复测新旧模型。

```bash
./mcs-docker -m loc test --checkpoint experiments/location/calendar/best.npz --out runs/calendar-test
./mcs-docker -m loc test --out runs/original-test
```

|地点打分方式|Top-1|Top-5|Top-10|MRR|
|---|---:|---:|---:|---:|
|最近到访|8.93%|27.97%|37.24%|0.17738|
|历史频次|17.48%|34.08%|39.45%|0.25314|
|前一版模型|22.39%|37.14%|42.41%|0.2920|
|新版移除日历分支|21.83%|36.85%|42.13%|0.28820|
|新版移除区域分数|22.59%|36.98%|41.97%|0.29279|
|新版移除记忆读写|22.79%|37.28%|42.61%|0.29584|
|新版完整模型|22.72%|37.31%|42.50%|0.29470|

[完整评测与区域命中](experiments/location/calendar/results.json) · [旧版评测](experiments/location/results.json) · [训练曲线](experiments/location/calendar/curve.csv)

新版前五区域命中率 44.11%，旧版为 43.07%。关闭日历分支会降低地点排名，关闭外部记忆后 MRR 略升。消融均为同一检查点的推理对照。训练时长、学习率和验证采样也与旧版不同，无法把新旧差异全部归因于日历信息。

## 从零训练

```bash
./loc-fetch
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./mcs-docker -m loc train --calendar --lr .0008 \
  --steps 18000 --every 600 --out runs/calendar
./mcs-docker -m loc test --checkpoint runs/calendar/best.npz --out runs/retrained
```

训练种子 31，批量 64，18,000 次更新共 1,152,000 次样本抽取。每 600 次用完整 19,042 个验证查询比较 MRR。第 3,600 次取得 0.28739，末轮降至 0.28119。仅保存验证最优权重。实际训练设备为 RTX PRO 5000 72GB。若使用 CPU 镜像，略去 GPU 镜像构建与环境变量即可。输出路径需为新目录。

本分支保留共用 Docker 镜像、数值工具和历史代码。通用空地协同训练、数据说明及其录制请看 [jax 主分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-time-aware-location-prediction --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
