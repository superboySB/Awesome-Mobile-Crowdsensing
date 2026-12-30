# 在 RLlib 中调用 JAX 环境

[RLlibCrowdSim](../mcs/rllib_env.py) 通过 [Ray 的 MultiAgentEnv 接口](https://docs.ray.io/en/latest/rllib/multi-agent-envs.html) 运行一支空地协作队伍。它直接调用主线的 `World.reset`、`World.advance` 和 `policy.observe`。这个可选镜像验证环境接入和采样，训练、评估与回放使用[主线 JAX 命令](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 构建与检查

在仓库根目录执行。基础镜像与增量依赖分别由 [CPU 锁文件](../docker/requirements-cpu.lock) 和 [RLlib 锁文件](../docker/requirements-rllib.lock) 固定。后者包含 Ray 2.61.0 和 Gymnasium 1.2.2。构建完成后不需要网络、显卡或 Ray 集群。

```sh
BACKEND=cpu ./mcs-docker build
docker build -f docker/Dockerfile.rllib -t mcs-jax:rllib .
MCS_IMAGE=mcs-jax:rllib ./mcs-docker -m pytest -q -p no:cacheprovider tests_jax/test_rllib_env.py
MCS_IMAGE=mcs-jax:rllib ./mcs-docker -m mcs.rllib_env
```

最后一条命令先调用 RLlib 的 `check_multiagent_environments`，再使用种子 42 重置环境，按合法动作均匀采样。默认场景为 KAIST 移动用户、两机两车、车辆沿道路移动。JSON 包含步数、单队累计奖励、平均 AoI 和完成的应急请求数。实测一局共 120 步，平均 AoI 约为 45.67 个时隙，完成 4 个请求。这里的单局随机策略用于检查接入是否正常。

## 接入现有策略

下例在容器中加载旧金山的带权到达数据，使用个体奖励。接入学习策略时，把固定动作换成策略输出，并用 `action_mask` 屏蔽不可行动作。

```sh
MCS_IMAGE=mcs-jax:rllib ./mcs-docker -c '
from mcs.rllib_env import RLlibCrowdSim
env = RLlibCrowdSim({"city": "sf", "mode": "arrival", "reward": "local"})
obs, infos = env.reset(seed=42)
actions = {aid: 0 for aid in obs}
obs, rewards, terminated, truncated, infos = env.step(actions)
print(rewards, infos["cars_0"]["aoi"])
env.close()
'
```

传入环境的字典接受 [Config](../mcs/world.py) 的字段和 `reward`。默认 `team` 把同一份团队奖励发给所有个体，计算团队回报时取其中一份即可。`local` 对成功采集、响应和中继分别计入对应个体的贡献。每个时隙都按名称读取全部 `drones_0`、`cars_0` 等智能体的动作，传入字典的顺序不影响结果。动作空间为 `Discrete(9)`，编号 0 表示原地等待。选择被屏蔽的动作时，仿真器执行等待。缺失车辆、额外车辆或越界编号会触发错误。

每个智能体的观测均为 Gymnasium Dict，所有字段均为 float32。令 A 表示车辆与无人机总数，E 表示本局预留的应急请求数。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `vector` | `7 + 9 × policy.WIDTH` | 自身归一化位置、速度、余电、机型标识、时间占比，以及主线策略的九组候选动作特征 |
| `grid` | `10 × 10` | 以本机或本车为中心，边长为感知半径 4 倍的局部常规用户 AoI 网格，第一维向东，第二维向北 |
| `state` | `6A + 100 + 3E + 1` | 全队车辆状态、全图 AoI 网格、已发布且待响应请求的坐标与等待时间、时间占比，适合集中式价值网络 |
| `action_mask` | `9` | 每个候选动作是否可用，1 表示可用 |

AoI 网格按单元内用户取均值，再除以 `horizon + 1`，空单元为零。未发布或已经处理的请求在全局状态中占位为零，局部向量只编码待响应请求。若要评估分散执行能力，应让策略网络只读取 `vector`、`grid` 和 `action_mask`，将 `state` 留给集中式价值网络。

时域是已知的任务长度，最后一步所有个体及 `__all__` 的 `terminated` 均为真。`truncated` 保持为假。下一局从 `reset` 开始。每个个体的 `infos` 都附带同一份本时隙团队指标。
