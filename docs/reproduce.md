# t-LocPred · 基于签到历史的兴趣区域与下一地点预测

参考 [Time-Aware-Location-Prediction](https://github.com/BIT-MCS/Time-Aware-Location-Prediction/tree/1b5a6e476ba6e8e318203ddb6e9897cf128d75b6) 的 ConvAOI、位置寻址记忆和时间注意力 LSTM。这里的 AoI 指兴趣区域。输入为前七个有签到的日期、最近 50 条签到和查询小时，预测下一个活跃日第一次签到所在的网格和地点。它为感知任务提供需求预测实验，单独评估，无人机策略没有使用用户未来位置。

## 容器复现

原仓库没有附默认 Weeplaces 训练集和中间数组。本分支采用其 [预处理配置](https://github.com/BIT-MCS/Time-Aware-Location-Prediction/blob/1b5a6e476ba6e8e318203ddb6e9897cf128d75b6/one_day_data_general/conf.py) 支持的 [Stanford SNAP Gowalla 签到数据](https://snap.stanford.edu/data/loc-gowalla.html)。完整下载约 105 MB。下载端固定校验摘要，数据与临时数组只写入忽略的 runs 目录。原始签到、标识和用户路线不随 Git 发布。

```bash
git switch jax-time-aware-location-prediction
./mcs-docker build
./loc-fetch
./mcs-docker -m pytest -p no:cacheprovider -q tests_loc
./mcs-docker -m loc test --out runs/check
```

仅 `./loc-fetch` 使用联网容器。首次执行需下载并解压扫描，已存在的压缩文件会先校验再复用。比较 `runs/check/results.json` 和[发布评测](../experiments/location/results.json)。测试在 CPU 上完成。若要从零训练，执行下列命令，输出路径须为新目录。

```bash
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./mcs-docker -m loc train --out runs/fit
./mcs-docker -m loc test --checkpoint runs/fit/best.npz --out runs/retest
```

## 数据与模型

* [预处理](../loc/data.py)按上游 Stockholm 边界截取 339,026 条记录，以 Europe/Stockholm 本地日分组，格网 64×64。2010 年 9 月前用于训练，9 月验证，10 月测试，按目标日切分，分别得到 76,487、19,042、15,576 个查询。测试时可用更早的实测历史。查询小时已知，模型不预测到访时间。每个有记录的日期最多用最后 16 次签到生成六个四小时时段的网格，间隔为空的日期跳过。
* 仅按训练日期统计地点频率和常驻网格，保留最常见 1,024 处。个人历史中其余地点用共享未知嵌入，按相等关系识别再次访问，至多追加 50 个不同候选。训练结束后出现的全新地点不会获得新的可训练参数。没有进入候选集的真实地点也留在评估分母中。
* [JAX 模型](../loc/model.py)用空间分块保留 64×64 的格内信息，8×8 特征图经过 3×3 ConvLSTM，为每个格预测分数。加近期访问和时段残差。下一地点分支按访问的网格建立稀疏记忆，每步擦写并按内容读出。LSTM、读出和按查询小时加权的历史隐状态联合打分。历史指针允许在常用词表以外推荐过去访问过的地点。
* 原始项目的两个训练入口在此改成联合优化，地点交叉熵只在候选可达时计算，所有样本使用 0.35 倍网格交叉熵。采用 32 维循环状态、可微稀疏记忆和 AdamW，未加载原 PyTorch 参数。一次训练固定种子 31，RTX PRO 5000 72GB，6,000 次批量 64 的更新。每 200 次按验证集每十条抽一条的前 1,792 个查询计算平均倒数排名（MRR），第 1,200 次选中。[权重和曲线](../experiments/location/)可用于复核。

## 完整时间留出测试

|方法|首选命中|前 5 命中|前 10 命中|MRR|候选覆盖|
|---|---:|---:|---:|---:|---:|
|最近到访|8.93%|27.97%|37.24%|0.1774|64.42%|
|历史频率|17.48%|34.08%|39.45%|0.2531|64.42%|
|只保留常见地点|9.07%|13.84%|15.43%|0.1138|31.79%|
|关闭区域打分|21.78%|36.96%|42.03%|0.2872|64.42%|
|关闭记忆读写|22.42%|37.20%|42.50%|0.2924|64.42%|
|完整模型|22.39%|37.14%|42.41%|0.2920|64.42%|

区域头独立的前 5 网格命中率为 43.07%。长尾候选提高了可达上限。去掉记忆读写的点估计稍高，这次实验不能证明外部记忆有独立收益。关闭分支的结果来自同一个模型的推理对照，没有按相同预算另行重训。跨日期可复用同一个人的历史，不能解读为新用户冷启动测试。
