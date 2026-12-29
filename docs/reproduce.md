# SIMS · 利用历史序列与社交关系预测下一次评分类别

这里复现 [SIMS](https://github.com/BIT-MCS/SIMS/tree/9f0dee155162af8a813d60dbbca442072b97e717) 的 Ciao 商品兴趣预测任务。给定用户和至多五位邻居的历史序列，模型对下次评论的 28 个商品类别排序。数据来自真实评论，未使用签到替代数据。该分支研究移动群智感知中的需求预测问题，**未将商品类别映射为地理 PoI，也未将预测结果接入无人机调度**。它无法据此给出路网覆盖、采集效率或用户下次实际到访位置。

在严格按日期回放的 53,010 条测试评论上，共评关系模型三次训练的平均 MRR 为 **0.59778**，仅个人历史为 **0.59828**，按历史频次排序为 **0.57828**。两种训练模型都优于频次基线。三次配对中共评关系只在种子 1 略有提升，现有结果不足以证明社交输入能稳定改善排序。

![Ciao 测试排序指标与验证曲线](../experiments/sims/paired/results.svg)

## 在 Docker 中重建与评测

在仓库根目录用 Bash 执行。宿主只需现成的 Git 和 Docker，GPU 训练还需可用的 NVIDIA 容器运行时。脚本使用当前用户写入已忽略的 `runs/`。镜像构建和下载需要联网，训练、预处理、测试与报告在断网容器内进行。

```bash
git switch jax-sims
./mcs-docker build
./mcs-docker -m pytest -p no:cacheprovider -q tests_jax/test_sims.py
./fetch-ciao
./mcs-docker -m sims prepare
cmp runs/dataset.json experiments/sims/dataset.json

./mcs-docker -m sims report runs/rechecked \
  experiments/sims/{peer,trust,replica,personal,no_ae,lstm,peer2,peer3,personal2,personal3}
```

`fetch-ciao` 验证两个压缩包的 SHA-256。若源站漏发中间证书，脚本从 DigiCert 获取并核验固定摘要的 GandiCert，再用系统信任链验证 HTTPS。也可把[原始评分及关系包](https://www.cse.msu.edu/~tangjili/datasetcode/ciao.zip)和[带时间戳的评分包](https://www.cse.msu.edu/~tangjili/datasetcode/ciao_with_rating_timestamp.zip)按原文件名放进 `runs/` 后执行同一流程。重复执行 `report` 时指定新的输出目录，脚本会拒绝覆盖旧报告。

`prepare` 生成本地 `runs/prefixes.npz` 及 [dataset.json](../experiments/sims/dataset.json) 对应的摘要。原始评分、信任边和逐人序列都只留在本地。报告加载前，代码会复核预处理数据和验证集最佳权重的摘要。结果保存在 `runs/rechecked/`，可与下列归档逐项比较。

- [summary.json](../experiments/sims/paired/summary.json) 含 10 组训练参数、选中步数、模型校验值、Top-1 到 Top-5、F1、MRR、宏平均召回及种子间统计。
- [monthly.csv](../experiments/sims/paired/monthly.csv) 按月份汇总，[categories.csv](../experiments/sims/paired/categories.csv) 仅列出测试支持数至少 20 的类别。两个文件都不包含用户标识或单条行为。
- [results.svg](../experiments/sims/paired/results.svg) 右侧曲线来自首个模型目录的验证日志。棕色条使用时间未知的真实信任边。

## 数据与时间边界

[密歇根州立大学发布页](https://www.cse.msu.edu/~tangjili/trust.html)提供 [MAT 字段说明](https://www.cse.msu.edu/~tangjili/datasetcode/README_rating_timestamp.txt)和[类别编号](https://www.cse.msu.edu/~tangjili/datasetcode/catalog_ciao.txt)。`sims/data.py` 对带时间戳版本与常规版本的用户、商品、类别、打分和有用度五列逐行排序核对，匹配后使用常规包的 `trustnetwork.mat`。这里有 7,375 名评分者、284,086 条评分和 111,781 条有向信任边。带时间戳包另附的 `trust.mat` 覆盖范围较小，未用它替换完整信任图。

时间范围为 2000-05-30 至 2011-04-12，每日时间戳统一在 UTC 07:00。按时间升序，**同一天先生成所有预测样本，再写入任何一条当天评分**。当天历史更新按用户、商品、类别编号确定顺序。每位用户第一次发评当天的所有事件只用来建立历史。此后每条评分各为一个目标，同一天同一用户可有多个共用前缀的目标。验证和测试采用滚动历史，权重冻结，较早日期已经发生的事件可以进入后来日期的输入。评分值和有用度均不输入模型。

| 切分 | 日期范围，包含首尾 | 目标数 | 有共评邻居 | 有信任邻居 |
|---|---|---:|---:|---:|
| 训练 | 截至 2007-03-01 | 172,310 | 169,531 | 158,511 |
| 验证 | 2007-03-02 至 2009-01-01 | 38,686 | 38,033 | 36,940 |
| 测试 | 2009-01-02 至 2011-04-12 | 53,010 | 52,734 | 52,041 |

三种邻居输入各有不同的适用范围。

- `--graph peer` 建立按时间更新的共评图。每次写入评论时，和同一商品最近 20 条评论的其他作者建立或刷新双向联系。每人保留最近五个不同邻居。边和类别序列都只依赖过去评论，未使用真实信任边。共评只代表相似的消费兴趣。
- `--graph none` 关闭所有邻居输入，保留相同的个人历史和模型容量作为对照。
- `--graph trust` 沿实际信任图取历史上最近活跃的五个出邻居。评论日期依旧严格早于目标，但数据未记录信任边出现日期。这组实验假设在开始时已知整张图，存在使用未来关系的可能，单列为传导式对照，不用于时间严格的结论。

## 重训所有模型

下面按顺序运行，单卡一次一个训练容器。无 GPU 时可略去 GPU 构建和环境变量设置，沿用 CPU 镜像，运行时间会增加。不同设备或库版本的浮点运算和验证选点可能略有变化。

```bash
BACKEND=gpu ./mcs-docker build
export BACKEND=gpu GPU=0
./mcs-docker -m sims train runs/peer
./mcs-docker -m sims train runs/trust --graph trust
./mcs-docker -m sims train runs/replica --graph trust --profile 0 --ae 0
./mcs-docker -m sims train runs/personal --graph none --ae 0
./mcs-docker -m sims train runs/no_ae --ae 0
./mcs-docker -m sims train runs/lstm --dnc 0
for s in 2 3; do
  ./mcs-docker -m sims train "runs/peer$s" --seed "$s"
  ./mcs-docker -m sims train "runs/personal$s" --seed "$s" --graph none --ae 0
done
unset BACKEND GPU
./mcs-docker -m sims report runs/retrained \
  runs/{peer,trust,replica,personal,no_ae,lstm,peer2,peer3,personal2,personal3}
```

每组从训练事件中等概率有放回采样 4,000 批，每批 128 条。十组共处理 5,120,000 个样本。AdamW 学习率从 0.001 线性降至 0.0001，ε 为 1e−5，权重衰减为 1e−6，梯度范数上限为 2。第 0 步及之后每 400 步比较完整验证集 MRR，仅在严格改善时更新 `best.npz`。训练档案中 `validation.csv` 的 ce、ae、accuracy 为当前训练批次统计，第 0 步填零。MRR 和各项 Top-k 来自验证集。设备、编译时间和不含验证的训练时间见各目录 `timing.json`，本次使用 RTX 4070 Ti SUPER。

本地 `last.npz` 保存当前参数及优化器状态，训练批次的随机键由种子和绝对步数派生。下例展示保持学习率计划不变的中断和恢复，归档的 `best.npz` 仅用于评测。

```bash
BACKEND=gpu ./mcs-docker -m sims train runs/resumable --until 800
BACKEND=gpu ./mcs-docker -m sims train runs/resumable --resume
```

## JAX 模型与上游差异

[原项目数据代码](https://github.com/BIT-MCS/SIMS/blob/9f0dee155162af8a813d60dbbca442072b97e717/data_op.py)要求三份未随上游发布的 `ciao_{train,test,friendship}.txt`。原训练按随机时点抽活跃用户，目标为其在该时点前最后一次评论，朋友前缀可能晚于目标。原测试读取朋友的完整测试序列，[训练入口](https://github.com/BIT-MCS/SIMS/blob/9f0dee155162af8a813d60dbbca442072b97e717/main.py)还用测试 MAP 选择模型。本实现保留其训练结束时间戳 1172732400，重新划分验证与测试日期，按目标日期截取全部序列。测试以评论为单位，活跃用户权重更高。该协议不能与论文数字直接横比。

[原编码器](https://github.com/BIT-MCS/SIMS/blob/9f0dee155162af8a813d60dbbca442072b97e717/dnc_seq2seq/model.py)配置 15 维嵌入、16 层 128 维 DNC 控制器、8×8 记忆、单读头和 30 类。这里按 MAT 中实际出现的 28 类输出，保留嵌入、记忆规格和共享序列编码，用单层 64 维 LSTM 控制器。本人和每个邻居各取最近 16 个类别，左侧补零，屏蔽空位置的全部状态更新。空序列表示固定为零。`sims/model.py` 通过 `vmap` 并行处理全部用户与邻居，`lax.scan` 沿时间推进显式记忆读写、按占用量分配、释放、擦除、内容寻址和时序链接的双向读取。`jit` 编译训练更新和预测。

五个邻居的编码拼接压缩至 64 维，再和个人编码拼接分类。原代码实际训练交叉熵分类，README 提到的社交自编码在公开模型里只有投影层。本实现增加解码器，从社交表示重建各邻居前缀中的类别分布，忽略缺失邻居，辅助交叉熵系数默认为 0.1。另增加仅由本人历史计算的两项先验，设类别 c 的累计次数为 n，最近 16 次按 `exp(-0.25 × 距最后一次的序号差)` 加权的次数为 r，在分类分数上加 `a log(0.5+n) + b log(1+4r)`，可训练系数 a、b 初始为 1 和 0.4。`replica` 同时关闭重建与先验，保留真实信任关系、DNC 与分类损失，属于更接近上游结构的缩小版对照。

## 同一批测试评论的对照

每条评论有一个正确类别，MRR 等于上游的单标签 MAP，F1@k 等于 2 × Top-k / (k+1)。计数基线使用训练集全局频率打破平局，残余同分按类别编号从小到大排列。下表模型结果均使用第一个种子。

| 排序方式 | MRR ↑ | Top-1 ↑ | Top-5 ↑ |
|---|---:|---:|---:|
| 训练集全局频率 | 0.23248 | 2.92% | 40.50% |
| 本人最近一次 | 0.47305 | 36.61% | 56.13% |
| 本人累计频次 | 0.57828 | 42.18% | 77.41% |
| 本人近期衰减频次 | 0.58074 | 43.54% | 76.07% |
| 固定系数的双项先验 | 0.59439 | 44.26% | 78.38% |
| peer 未训练，含先验 | 0.59265 | 44.31% | 77.98% |
| personal 仅个人历史 | 0.59767 | 44.97% | 78.27% |
| lstm 去掉外部记忆 | 0.59763 | 44.87% | 78.30% |
| no_ae 去掉社交重建 | 0.59835 | 45.03% | 78.30% |
| peer 共评图与记忆 | 0.59846 | 45.00% | 78.41% |
| replica 无日期的信任图，缩小版 | 0.58413 | 43.99% | 75.46% |
| trust 无日期的信任图，含先验和重建 | 0.59934 | 44.98% | 78.53% |

在种子 1、2、3 上，peer 的 MRR 样本标准差为 0.00087，personal 为 0.00065。两个模型平均值之差约为 −0.00050。固定先验已经贡献了大部分提升，增加社交重建和外部记忆的单次消融差异很小。若业务要求严格的历史可用性，建议先用 personal 做基准。信任图结果单独保留用于方法验证，不能据此推断社交影响的因果效应。

## 引用

- Wang, Piao, Liu, Zhou, Tang. [Modeling User Interests With Online Social Network Influence by Memory Augmented Sequence Learning](https://doi.org/10.1109/TNSE.2020.3044964). IEEE TNSE 8(1), 541–554, 2021.
- Tang, Gao, Liu. *mTrust: Discerning Multi-Faceted Trust in a Connected World*. WSDM, 93–102, 2012. Tang, Gao, Liu, Das Sarma. *eTrust: Understanding Trust Evolution in an Online World*. KDD, 253–261, 2012. 两篇见 [Ciao 数据说明](https://www.cse.msu.edu/~tangjili/datasetcode/README_rating_timestamp.txt)。
