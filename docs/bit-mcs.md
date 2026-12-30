# BIT-MCS 公开项目清单

本页记录上游情况。已发布的实验分为 15 个直接感知任务和 3 个辅助预测任务。[本仓库分支与结果](../README.md#6-相关复现)汇总了每项的输入、对照和不足。[固定提交清单](../scripts/branches.tsv)和[批量检查脚本](../scripts/check_branches.sh)用于独立验证。缺失的上游训练集和仿真器会在各自说明里单独标出。

2026-12-29 固定上游快照，2026-12-30 再次核对公开项目范围。对照 [组织仓库页](https://github.com/orgs/BIT-MCS/repositories) 与 [公开 API](https://api.github.com/orgs/BIT-MCS/repos?type=public&per_page=100)，按默认分支头部提交核查 20 个公开库。下表的仓库链接固定到完整提交。15 个项目直接研究感知、覆盖、激励或采集调度，4 个项目研究预测或自动驾驶，1 个项目提供成果展示。

表内路径均相对相应的上游仓库。这里记录源码和数据清单的静态核查结果。具体运行过的环境、硬件、训练规模和效果见各实现分支的复现记录。许可证按 GitHub 仓库元数据与根目录文件记录。“未标明”表示未发现根目录授权文件，数据、论文及第三方子模块还可能有各自条款。

## 空地协同、信息年龄与通信

| 上游快照与许可证 | 任务及数据 | 训练、环境与评测入口 | 实现与复现注意事项 |
|---|---|---|---|
| [GCRL-min-AoI](https://github.com/BIT-MCS/GCRL-min-AoI/tree/c44258f78d94bd73e0539745d4ff4f3d8ee55b75) <br> `c44258f78d` · MIT | 无人机追踪移动用户，降低 AoI。`envs/crowd_sim/dataset/` 有 Purdue 59 人、NCSU 33 人、KAIST 92 人等轨迹。 | 训练 `train_our_policy.py`，评测 `test_our_policy.py`、`test_random.py`，环境 `envs/crowd_sim/crowd_sim.py`。 | 默认 2 架无人机，120 步，每步 15 秒。关系图卷积分别估计价值和用户运动，`policies/model_predictive_rl.py` 做有限深度规划。 |
| [DRL-UCS-AoI-Threshold](https://github.com/BIT-MCS/DRL-UCS-AoI-Threshold/tree/ca57bb8b50c417a14634fad6aaf992cf07aa5ab2) <br> `ca57bb8b50` · GPL-3.0 | 阈值 AoI 约束下的无人机感知。北京 244 点、旧金山 251 点，各含位置、权重、到达数组。 | 在 `DRL_UCS_AoI/adept/` 中使用 `scripts/actorlearner.py`、`scripts/evaluate.py`、`config/{bj,sf}.json` 和 `env/env_ucs/`。 | IMPALA、Transformer、独立回报。原脚本依赖运行目录，配置写死日志路径和 GPU 编号。两城地图、障碍和时间尺度需要单独保留。 |
| [DRL-freshMCS](https://github.com/BIT-MCS/DRL-freshMCS/tree/6101d6e76c0b33c7c53e22585e9a53f55939c969) <br> `6101d6e76c` · MIT | 多天线空地采集与数据更新。RealAoI 使用 2 架无人机、每机 10 根天线、256 个点、5 Mbit 更新包。 | `train.py`、`eval.py`、`configs/realAoI_iqn_lstm.json`，环境与点集在 `mimo_aoi_envs/real_aoi/`。 | Rltime 的 IQN 分位数价值学习、CNN-LSTM、经验回放。配置为 32 个环境、250 步，检查成功传输与 AoI 重置条件。 |
| [DRL-eFresh](https://github.com/BIT-MCS/DRL-eFresh/tree/ede3da86792082ebae4873c90b03fd2b2a7cb92f) <br> `ede3da8679` · MIT | 延迟敏感采集，2 架无人机、256 个点、中心基站。 | `main.py` 读取 `main_setting.py`，环境和布局见 `environment/uav_collection/`。另有 `test_random_agent.py`。 | PPO 高斯动作，循环网络融合 AoI、信噪比和完成信息。默认 15 进程、500 步，空间与关系注意力开关默认关闭。测试路径需改。 |
| [human_drone_SC](https://github.com/BIT-MCS/human_drone_SC/tree/7bc426c4646e0e680d9b8619f0bdce347d0e2df5) <br> `7bc426c464` · 未标明 | 人机共同采集固定点。KAIST 有 92 人、131 点，NCSU 有 35 人、104 点。两场景各设 6 架无人机与 6 个充电站。 | `code/main.py`，场景 `code/environment/{KAIST,NCSU}/`，训练和测试 `code/method/fd_mappo_cubicmap/`。 | 去中心化 PPO 与 Cubic Map 稀疏写入、注意力读出。提供 NPY 字典和 PTH 权重，加载对象前需核查格式。 |
| [hi-MADRL](https://github.com/BIT-MCS/hi-MADRL/tree/dc07fcf6691cec271c7db9b0311433de70756a22) <br> `dc07fcf669` · 未标明 | 无人机和地面车合作，兼顾采集、公平与能耗。Purdue、NCSU 的 CSV 和 GraphML 在 `source_code/data/`，另含聚类位置。 | `source_code/main_PPO_vecenv.py`，`source_code/src/envs/{roadmap_env,noma_env}/`，算法在 `src/algo_roadmap/`。 | 混合动作 PPO、个体差异 EOI 与异构协作 HCoPO。可核对中继 NOMA 和分角色奖励。已提供轨迹 NPZ，目录名 pretrained 不保证存在可加载策略。 |

## 覆盖、补能与多任务调度

| 上游快照与许可证 | 任务及数据 | 训练、环境与评测入口 | 实现与复现注意事项 |
|---|---|---|---|
| [DRL-EC3](https://github.com/BIT-MCS/DRL-EC3/tree/3f6fc8afe7ddea615e0e8f3f9f0fdfd6a6cd6db6) <br> `3f6fc8afe7` · MIT | 无人机通信覆盖与公平。默认 2 机，能量 500，地图、障碍和初始点写入环境。 | `experiments/train.py`、`experiments/test.py`、`experiments/env0/data_collection0.py`。 | MADDPG 连续移动。公开实现和 Edics 的 Python 文件逐字相同，README 标题也写作 Edics。解释覆盖和采集实验时须分别声明指标。 |
| [Edics](https://github.com/BIT-MCS/Edics/tree/8a9f8ec945c6fee857e513a8f933d2bd1564fc82) <br> `8a9f8ec945` · MIT | 移动终端能效采集与地理公平。使用 `experiments/env0/env_setting0.py` 的场景参数。 | `experiments/train.py`、`experiments/test_random.py`、`experiments/env0/data_collection0.py`。 | 共用 `maddpg/trainer/maddpg.py`。默认 actor worker 数和循环长度均为 0，环境用 Jain 指数及采集能效。 |
| [e-Divert](https://github.com/BIT-MCS/e-Divert/tree/5259a57948178f0dfe6021c166f479fcb36abe18) <br> `5259a57948` · MIT | 有限电量、充电站和采集调度。默认 2 机，能量 50。 | `experiments/train.py` 和 `experiments/test.py` 改用 `experiments/crazy_env/data_collection4.py` 与 `env_setting3.py`。 | 沿用 Edics 的 MADDPG 核心，默认 5 个采样 worker、循环长度 3。关注补能速度和低电量安全阈值。 |
| [jPPO-ConvNTM](https://github.com/BIT-MCS/jPPO-ConvNTM/tree/4e0b932253c2cda20fb1753eda73e44476d6ca31) <br> `4e0b932253` · 未标明 | 多机边采集边充电，16×16 地图和 80×80 三通道观测。 | `code/uav2_charge1/exper_ppo_convmap/{main,test}.py`，`code/environment_new/environment_new_uav2_charge1/`。 | 联合 PPO，`code/conv_map/` 卷积外部记忆。仓库示例采用双机场景，明确区分充电与采集动作。 |
| [DRL-CEWS](https://github.com/BIT-MCS/DRL-CEWS/tree/7013a51d3731016f704d12e61645d67b83893c8b) <br> `7013a51d37` · 未标明 | 好奇心驱动的节能调度。2 机双充电场景，有稀疏、稠密环境和内置布局。 | `uav2_charge2/exper_dppo_curiosity/{main,train,params}.py`，`sparse_environment/`、`environment_new/` 和 `common_setting/`。 | 文档的 `run.py` 未随代码发布。参数默认测试、稀疏环境、EMD 内在奖励，PPO 每段 500 步。另有 RF、RND 与 ICM。 |
| [DRL-MTVCS](https://github.com/BIT-MCS/DRL-MTVCS/tree/780e0b41d3fff54c8fa5ea0335979b3f1ec1f225) <br> `780e0b41d3` · MIT | 共享策略学习 20 个 CrazyMCS 任务，考察采集量、公平和能耗。 | `experiment.py`、`pbt_train.py`、`test_crazymcs.py`，环境与地图在 `mcs_envs/{gym_base,env_setting}/`。 | IMPALA 与 V-trace，支持种群训练。默认 80 个 actor。需处理 TensorFlow 旧接口以及动态批处理依赖。 |
| [MADRL-PosVCS](https://github.com/BIT-MCS/MADRL-PosVCS/tree/fea053a5547d99daa9673b7c22e0a7c8c79e6d9f) <br> `fea053a554` · 未标明 | 跨楼层室内指纹周期采集。F3、F4 两层，默认 5 个智能体，28 个动作、250 步。 | `prepare_data/main.py`、`intermediate/data/`，`MAPPO/train/train.py`、`MAPPO/envs/env_core.py`、`MAPPO/env_render.py`。 | 带约束的 MAPPO、原始对偶乘子、VIME 信息增益与电梯机制。配置 `F2_3_floors.py` 中电梯开关默认关闭。含 pickle 中间数据。 |
| [DRL-DisasterVC](https://github.com/BIT-MCS/DRL-DisasterVC/tree/6291eea53e28b32995e098ba9d15446fcd6ee261) <br> `6291eea53e` · 未标明 | 灾害三维采集。公开默认配置为 Atari Space Invaders，未找到配套三维灾害环境和地图。 | `mcs/train.py`、`mcs/evaluate.py`、`mcs/config/default.json`、`mcs/env/openai_gym.py`。 | 可核对 IMPALA、重复回放、目标网络、关系注意力和像素控制。若另建灾害场景应登记数据与规则差异。 |
| [DRL-SIM](https://github.com/BIT-MCS/DRL-SIM/tree/da97faa607aebbd87ce544d3087139ed7e26c350) <br> `da97faa607` · 未标明 | 车辆参与感知决策与社会激励，内置 10 用户关系矩阵和 4 类任务。 | `generate_data.py` 打印随机图，实际环境由 `env_setting.py`、`environment.py` 控制。训练 `train.py`、`ppo_agent.py`。 | PPO 处理贡献量决策。用户收益含预算分摊、成本和两两社会关系项，另计平台收益。更新人数时需同步矩阵维度。 |

## 预测、驾驶和成果展示

以下项目涉及用户移动、需求或车辆系统。它们各自的输出和评测单位与采集调度不同，应单独报告。

| 上游快照与许可证 | 任务及数据 | 训练、环境与评测入口 | 实现与复现注意事项 |
|---|---|---|---|
| [Time-Aware-Location-Prediction](https://github.com/BIT-MCS/Time-Aware-Location-Prediction/tree/1b5a6e476ba6e8e318203ddb6e9897cf128d75b6) <br> `1b5a6e476b` · 未标明 | 签到序列预测感兴趣区域和下一位置。可作为移动目标预测模块。 | `one_day_data_general/main.py` 预处理，`step1model/ConvAOI/` 与 `step2model/mem-attLSTM/` 各有 `main.py`、`test.py`。 | ConvAOI 和记忆注意力 LSTM。此处 AoI 指兴趣区域。缺少载入器使用的 Weeplaces 数据及预处理 NPY。 |
| [AttConvLSTM](https://github.com/BIT-MCS/AttConvLSTM/tree/63c633fae40c8f7523d71fff26a2e565b22aecf7) <br> `63c633fae4` · 未标明 | 城市网格客流预测，可供传感需求预测使用。 | `code/AttConvLSTM/experiment/att_conv_lstm2/train.py`，数据接口位于 `environment/preprocessed_data_didi_8_5_5/`。 | 卷积 LSTM 和注意力。32×32 双通道流量，缺 HDF5 和预处理文件。导入路径与仓库目录名有出入。 |
| [SIMS](https://github.com/BIT-MCS/SIMS/tree/9f0dee155162af8a813d60dbbca442072b97e717) <br> `9f0dee1551` · 未标明 | 社交影响下预测下一类别，关联用户参与偏好。 | `main.py`、`test.py`、`data_op.py` 和 `dnc_seq2seq/`。 | 带外部记忆的序列模型和社交表示，默认 30 类。载入器要求 Ciao 评论和朋友关系，仓库未附原始训练数据。 |
| [Cadre](https://github.com/BIT-MCS/Cadre/tree/5a11e68544a1558bb3dfa2c4487d3aa59d4625c0) <br> `5a11e68544` · MIT | CARLA 城市视觉驾驶，面向底层车控。 | `main.py`、`env_wrapper.py`、`eval.py`，有 NoCrash 场景、路线与 `ppo_agent/`。 | 级联感知与 PPO。需要独立 CARLA 0.9.10 服务和外部感知权重。路网质点仿真不能验证该视觉驾驶任务。 |
| [U21A20519](https://github.com/BIT-MCS/U21A20519/tree/c19812140df958da4becb9f3b3bb0455035cc8bd) <br> `c19812140d` · 未标明 | 公共安全应急处置项目主页，展示边侧移动群智感知与协同计算成果。 | `index.html`、`site_assets/`。 | 包含项目介绍、图片和演示视频，无可训练模型、仿真器或训练集。 |
