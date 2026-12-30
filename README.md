# SIMS · Ciao 用户下一次会评价哪类商品

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

这里的图连接商品、用户和邻居。Ciao 兴趣预测数据没有可用的地理坐标。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

输入截至前一天的个人和邻居历史，对 28 类商品排序。接下来的 119 周里，**53,010 条评论**上的平均倒数排名为共评关系模型 0.59878、仅个人序列加全局趋势 0.60203、仅个人历史频次 0.57828。这次控制训练量后，关闭邻居输入的模型依然领先。

[![测试期逐周的商品类别预测与模型排名指标](showcase/replay.gif)](showcase/replay.mp4)

[交互回放](showcase/replay.html)　·　[逐帧数据](showcase/trace.json)　·　[校验清单](showcase/manifest.json)　·　[原实验与复现细节](docs/reproduce.md)

每个时间点对应连续七天的留出查询，最后一个区间较短。回放可切换共评 DNC 与个人 DNC，观察实际评价数量和模型首选类别之间的差距。折线显示完整测试期的每周排名和当前周位置。模型按评论时间分别推理，周度聚合只用于展示。

这一分支研究群智感知的前置需求预测。[原项目](https://github.com/BIT-MCS/SIMS/tree/9f0dee155162af8a813d60dbbca442072b97e717)评价商品兴趣。Ciao 的产品类别没有位置坐标，结果不能直接换算为路网热点、实际到访、采集量或无人机调度收益。

## 从公开数据重新生成

在仓库根目录执行以下命令。验证已提交的回放无需联网下载数据。重建时使用 CPU Docker，发布的 HTML 可下载后在本地浏览器直接打开。拖动时间轴、单步或播放均无需联网。GitHub 的 HTML 文件页只展示源文。

```bash
git switch jax-sims
./mcs-docker build
./mcs-docker -m mcs.verify
./replay-task
./mcs-docker -m pytest -p no:cacheprovider -q tests_jax/test_sims.py
```

首次执行 `./replay-task` 自动运行 `./fetch-ciao` 和 `./mcs-docker -m sims prepare`。下载容器验证 HTTPS 和压缩包的 SHA-256。后续步骤在断网容器完成。回放默认输出到 `runs/replay-check/`，可指定其他目录。打开 `replay.html`，拖动时间轴或切换模型。独立 `trace.json` 只包含聚合的类别数量和排名分布，无任何单条评论、用户编号、历史序列或信任边。校验器逐周核对样本数、首选分布、前五命中、平均倒数排名及两个模型文件的摘要。

## 数据和时间边界

[密歇根州立大学的 Ciao 数据](https://www.cse.msu.edu/~tangjili/trust.html)提供 7,375 名评分者的 284,086 条评分和 111,781 条有向信任边。上游要求的三份原切分文本未公开，本实现从 [MAT 数据](https://www.cse.msu.edu/~tangjili/datasetcode/README_rating_timestamp.txt)按时间重建。首次评论当天仅建立历史。同一时间戳的所有查询完成后才能写入该时刻的任何评分。

|用途|包含的评论日期|目标数|
|---|---|---:|
|训练|截至 2007-03-01|172,310|
|验证|2007-03-02 至 2009-01-01|38,686|
|测试|2009-01-02 至 2011-04-12|53,010|

主模型的邻居来自此前评论过同一商品的其他用户。每人最多五位，邻居的评论也只取目标日前的历史。原始信任边没有形成日期，提前读取整张信任图可能引入未来信息。真实信任版仅作补充对照，未用于主回放。

## 让模型随时间更新类别先验

[可微神经计算机](sims/model.py)在本人和邻居序列间共享编码器。每条序列最多取最近 16 类，补零不改变记忆。LSTM 控制器驱动 8 × 8 外部记忆，使用内容寻址、按占用量分配、擦写和时序链接读取。分类器同时考虑个人长期计数、近期衰减次数和序列表示。共评模型另从社交表示重建邻居类别分布。

- 前一版直接拼接五位邻居的表示。新模型通过可学习的匹配矩阵计算邻居与本人表示的相关性，屏蔽空槽，对有效邻居做归一化后再融合。
- [训练输入](sims/train.py)加入按日滚动的全局类别次数，半衰期为 30 天，各类加一平滑。只统计更早日期的可预测评论。对个人已经频繁评价的类别自动降低全局先验权重。评估过程中网络权重冻结，每日历史继续更新。
- 训练种子 1，共评版和仅个人序列版各 16,000 次更新，每批 128 条，共 409.6 万次样本抽取。AdamW 学习率由 0.00045 降到 0.000045。每 800 次在完整验证集上按 MRR 选择。共评版第 8,800 次最优，个人版第 14,400 次最优。两组均在 RTX PRO 5000 72GB 上完成。

## 复算同一批评论的结果

每条评论有且只有一个目标类别，位次为 r 时得分 1/r。MRR 按评论数平均。旧版每组 4,000 步，以下只比较种子 1 的检查点。旧版三种子结果、[原论文](https://doi.org/10.1109/TNSE.2020.3044964)及 Ciao 数据引用见[初版复现记录](docs/reproduce.md)。

|模型|MRR ↑|首选命中 ↑|前五命中 ↑|
|---|---:|---:|---:|
|个人历史频次|0.57828|42.18%|77.41%|
|固定长期与近期先验|0.59439|44.26%|78.38%|
|旧版个人序列|0.59767|44.97%|78.27%|
|旧版共评关系|0.59846|45.00%|78.41%|
|新共评模型|0.59878|45.00%|78.40%|
|新个人序列模型|0.60203|45.11%|79.29%|

共评版有很小的 MRR 改善，首选命中基本持平，前五略降。新个人序列模型对比共评版同时移除了邻居输入和重建损失，不能单独据此判断社交影响的因果效应。单一种子的长训结果也不代表统计显著性。

[共评权重和日志](experiments/sims/trend) · [个人权重和日志](experiments/sims/personal_trend) · [各模型汇总](experiments/sims/revised/summary.json) · [逐月指标](experiments/sims/revised/monthly.csv) · [分类指标](experiments/sims/revised/categories.csv)

```bash
./fetch-ciao
./mcs-docker -m sims prepare
cmp runs/dataset.json experiments/sims/dataset.json
./mcs-docker -m sims report runs/revised \
  experiments/sims/{trend,personal_trend,peer,personal,trust}
```

## 从零训练

```bash
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./mcs-docker -m sims train runs/trend \
  --adaptive 1 --updates 16000 --every 800 --lr .00045 --ae .035
BACKEND=gpu GPU=0 ./mcs-docker -m sims train runs/personal_trend \
  --adaptive 1 --updates 16000 --every 800 --lr .00045 --graph none --ae 0
./mcs-docker -m sims report runs/retrained runs/trend runs/personal_trend
```

先完成数据准备。训练和评测使用新输出目录。已有 NVIDIA 容器支持时可指定 GPU，使用 CPU 时忽略 GPU 镜像构建和环境变量。继续训练时使用相同参数加 `--resume`。

本分支保留共用 Docker 镜像、数值工具和历史代码。通用空地协同训练、数据说明及其录制请看 [jax 主分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-sims --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
