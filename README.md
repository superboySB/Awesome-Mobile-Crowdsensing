# Awesome-Mobile-Crowdsensing

This is a list of research resources on **Human-Machine Collaborative Sensing**
by AI-Driven Unmanned Vehicles, including related papers, simulation codes and default algorithms.

Prof. Liu often admonishes us with the phrase "**Talk is cheap, show me your code.**"
We should focus on making practical contributions to the Internet of Things and Artificial Intelligence communities.
To this end, this repository is continuously updated to help readers get inspired by our researches
(including **not only our papers but also our codes**), and realize their ideas in their own field.
To better align our research with industrial-grade applications, we always need to consider much more factors,
including larger scales, more agents, higher model training throughput, and faster simulation speeds.
Therefore, we explore several industrial tools and improve our somewhat outdated implementations of
our previous research. For example, we adopted Salesforce's distributed training framework,
called [Warp-Drive](https://catalog.ngc.nvidia.com/orgs/partners/teams/salesforce/containers/warpdrive),
an extremely fast end-to-end reinforcement learning architecture on a single or multiple Nvidia GPUs.

## Related Papers of our group

Each animated preview shows a run from the linked JAX implementation. Select it to open the full MP4. Entries without a public implementation retain their diagrams.

### 01 · [Ensuring Threshold AoI for UAV-assisted Mobile Crowdsensing by Multi-Agent Deep Reinforcement Learning with Transformer](https://ieeexplore.ieee.org/abstract/document/10181012)

[![Three UAVs collect packets in the Beijing simulation as the charts track deliveries and overdue queues.](docs/papers/threshold-aoi.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/8eba55aaf51adf9df397b3862faa5de6fbfdcb8f/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/DRL-UCS-AoI-Threshold) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-drl-ucs-aoi-threshold) · [Beijing MP4](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/8eba55aaf51adf9df397b3862faa5de6fbfdcb8f/showcase/replay.mp4) · [San Francisco MP4](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/8eba55aaf51adf9df397b3862faa5de6fbfdcb8f/showcase/sf/replay.mp4)

### 02 · [Exploring both Individuality and Cooperation for Air-Ground Spatial Crowdsourcing by Multi-Agent Deep Reinforcement Learning](https://ieeexplore.ieee.org/abstract/document/10184585)

[![Two UAVs and two cars collect data at NCSU. The map shows which car relays each flight’s data.](docs/papers/air-ground-cooperation.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/4ee553019aac300477d7d632117a2e7bbe6a87a3/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/hi-MADRL) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-hi-madrl) · [Full replay (MP4)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/4ee553019aac300477d7d632117a2e7bbe6a87a3/showcase/replay.mp4)

### 03 · [Air-Ground Spatial Crowdsourcing with UAV Carriers by Geometric Graph Convolutional Multi-Agent Deep Reinforcement Learning](https://ieeexplore.ieee.org/abstract/document/10184614)

![Ground vehicles carry and recharge UAVs at road stops. A UAV flies away from the road to collect data.](docs/papers/uav-carriers.svg)

Code — *comming soon*

### 04 · [Delay Sensitive Energy-Efficient UAV Crowdsensing by Deep Reinforcement Learning](https://ieeexplore.ieee.org/abstract/document/9540290)

[![Two UAVs split each 60-second interval between flight, sensor data collection and uploads to a base station.](docs/papers/delay-sensitive.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/62443ad27a65747ad2ba22bba09559667bca720d/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/DRL-eFresh) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-drl-efresh) · [Full replay (MP4)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/62443ad27a65747ad2ba22bba09559667bca720d/showcase/replay.mp4)

### 05 · [Human-Drone Collaborative Spatial Crowdsourcing by Memory-Augmented and Distributed Multi-Agent Deep Reinforcement Learning](https://ieeexplore.ieee.org/abstract/document/9835559)

[![Six UAVs fly over KAIST. The map shows pedestrian density and how people and drones share the work.](docs/papers/human-drone.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/b00a22ee2583b74c1851f2a4ffe0cad4e3318778/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/human_drone_SC) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-human-drone-sc) · [Full replay (MP4)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/b00a22ee2583b74c1851f2a4ffe0cad4e3318778/showcase/replay.mp4)

### 06 · [AoI-minimal UAV Crowdsensing by Model-based Graph Convolutional Reinforcement Learning](https://ieeexplore.ieee.org/abstract/document/9796732)

[![Two UAVs cover moving users at NCSU as the replay compares predicted and observed positions and tracks data age.](docs/papers/graph-planning.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/fde9321bca9aaf66a77ebce040dc5be9999328ca/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/GCRL-min-AoI) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-gcrl-min-aoi) · [Full replay (MP4)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/fde9321bca9aaf66a77ebce040dc5be9999328ca/showcase/replay.mp4)

### 07 · [Energy-Efficient 3D Vehicular Crowdsourcing for Disaster Response by Distributed Deep Reinforcement Learning](https://dl.acm.org/doi/abs/10.1145/3447548.3467070)

[![Two 3D views compare IMPALA and Frontier flights among simulated buildings on a KAIST map.](docs/papers/disaster-response.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/c7312be72f767230eaa686bc1d4d1f5edf57956a/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/DRL-DisasterVC) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-drl-disastervc) · [Full replay (MP4)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/c7312be72f767230eaa686bc1d4d1f5edf57956a/showcase/replay.mp4)

### 08 · [Mobile Crowdsensing for Data Freshness: A Deep Reinforcement Learning Approach](https://ieeexplore.ieee.org/abstract/document/9488791)

[![Two UAVs receive sensor updates as the dashboard tracks packet counts, duplicate updates and mean data age.](docs/papers/multi-antenna.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/44dd1494816c21b579e707bcd15f6f2bdd243c8e/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/DRL-freshMCS) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-drl-freshmcs) · [Full replay (MP4)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/44dd1494816c21b579e707bcd15f6f2bdd243c8e/showcase/replay.mp4)

### 09 · [Social-Aware Incentive Mechanism for Vehicular Crowdsensing by Deep Reinforcement Learning](https://ieeexplore.ieee.org/abstract/document/9173810)

[![A heatmap tracks ten vehicles’ contributions across 64 tasks alongside their rewards and remaining energy.](docs/papers/social-incentives.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/61161b98f182008038aa5aea237e81b2e50224b6/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/DRL-SIM) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-drl-sim) · [Full replay (MP4)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/61161b98f182008038aa5aea237e81b2e50224b6/showcase/replay.mp4)

### 10 · [Distributed and Energy-Efficient Mobile Crowdsensing with Charging Stations by Deep Reinforcement Learning](https://ieeexplore.ieee.org/abstract/document/8821415)

[![Two UAVs collect data and recharge as the charts track their batteries and the energy left at five stations.](docs/papers/charging-detour.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/d5377b7bc05a97c1df12a3a4f0bdaa74f16be30f/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/e-Divert) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-e-divert) · [Full replay (MP4)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/d5377b7bc05a97c1df12a3a4f0bdaa74f16be30f/showcase/replay.mp4)

### 11 · [Free Market of Multi-Leader Multi-Follower Mobile Crowdsensing: An Incentive Mechanism Design by Deep Reinforcement Learning](https://ieeexplore.ieee.org/abstract/document/8758205)

![Competing task publishers offer payments. Mobile participants choose tasks and send observations back to the publishers.](docs/papers/sensing-market.svg)

Code — *comming soon*

### 12 · [Energy-Efficient Mobile Crowdsensing by Unmanned Vehicles: A Sequential Deep Reinforcement Learning Approach](https://ieeexplore.ieee.org/abstract/document/8944303)

![An unmanned vehicle moves between data locations and charging stations. A recurrent policy uses past observations to select the next action.](docs/papers/sequential-collection.svg)

Code — *comming soon*

### 13 · [Energy-Efficient UAV Crowdsensing with Multiple Charging Stations by Deep Learning](https://ieeexplore.ieee.org/abstract/document/9155535)

[![Two UAVs switch between sensing and charging as attention shifts across four ConvNTM memory slots.](docs/papers/charging-memory.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/8de6659560984a2bcd12eee1cd6dc7fe6345d4bc/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/jPPO-ConvNTM) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-jppo-convntm) · [Full replay (MP4)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/8de6659560984a2bcd12eee1cd6dc7fe6345d4bc/showcase/replay.mp4)

### 14 · [Multi-Task-Oriented Vehicular Crowdsensing: A Deep Learning Approach](https://ieeexplore.ieee.org/abstract/document/9155393)

[![Two UAVs visit data collection sites on test map 17 as the dashboard tracks battery levels and movement choices.](docs/papers/multi-task.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/3c8969bb07b8101e7098128fcf499880f22691b4/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/DRL-MTVCS) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-drl-mtvcs) · [Full replay (MP4)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/3c8969bb07b8101e7098128fcf499880f22691b4/showcase/replay.mp4)

### 15 · [Distributed Energy-Efficient Multi-UAV Navigation for Long-Term Communication Coverage by Deep Reinforcement Learning](https://ieeexplore.ieee.org/abstract/document/8676325)

![Connected UAVs navigate using local information and maintain overlapping coverage for mobile ground users.](docs/papers/uav-network.svg)

Code — *comming soon*

### 16 · [Curiosity Driven Energy-Efficient Worker Scheduling in Vehicular Crowdsourcing: A Deep Reinforcement Learning Approach](https://ieeexplore.ieee.org/abstract/document/9101657)

[![Two UAVs explore a map of 100 sensing sites. Charts compare prediction error and the novelty bonus after repeat visits.](docs/papers/curiosity.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/c4b882f6ca6d488f0d82f54be9834b2967fbda6b/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/DRL-CEWS) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-drl-cews) · [Full replay (MP4)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/c4b882f6ca6d488f0d82f54be9834b2967fbda6b/showcase/replay.mp4)

### 17 · [Blockchain-enabled Data Collection and Sharing for Industrial IoT with Deep Reinforcement Learning](https://ieeexplore.ieee.org/abstract/document/8594641)

![Industrial devices send readings to a mobile collector. A blockchain network supports sharing among authorized parties.](docs/papers/industrial-iot.svg)

Code — *comming soon*

### 18 · [Energy-efficient distributed mobile crowd sensing: A deep learning approach](https://ieeexplore.ieee.org/abstract/document/8664596)

[![Two UAVs collect data while four grids show each aircraft’s local observations at two scales.](docs/papers/distributed-sensing.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/d77903e9e7571e233e4d43fb6ddffeec51c60100/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/Edics) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-edics) · [Full replay (MP4)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/d77903e9e7571e233e4d43fb6ddffeec51c60100/showcase/replay.mp4)

### 19 · [Online Quality-Aware Incentive Mechanism for Mobile Crowd Sensing with Extra Bonus](https://ieeexplore.ieee.org/abstract/document/8502067)

![Participants arrive at different times. The platform allocates base payments and an extra bonus for quality contributions.](docs/papers/quality-bonus.svg)

Code — *comming soon*

### 20 · [Energy-efficient UAV control for effective and fair communication coverage: A deep reinforcement learning approach](https://ieeexplore.ieee.org/abstract/document/8432464)

[![Two UAVs navigate around obstacles as charts track collection, coverage and the distance between them.](docs/papers/fair-coverage.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/a0e69e6f3463d8ed9e44d69b6dfb2b5c2e2ffa63/showcase/replay.mp4)

[Official code](https://github.com/BIT-MCS/DRL-EC3) · [JAX refactor](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-drl-ec3) · [Full replay (MP4)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/a0e69e6f3463d8ed9e44d69b6dfb2b5c2e2ffa63/showcase/replay.mp4)

### 21 · [Learning-based Energy-Efficient Data Collection by Unmanned Vehicles in Smart Cities](https://ieeexplore.ieee.org/abstract/document/8207610/)

![A self-driving charging vehicle follows the road to meet a UAV after an aerial data collection flight.](docs/papers/mobile-charging.svg)

Code — *comming soon*


## Install up-to-date image
To always get the latest GPU optimized software,
we recommend you to use [Nvidia NGC](https://catalog.ngc.nvidia.com/orgs/partners/teams/salesforce/containers/warpdrive)
(which fully supports all kinds of Nvidia devices, such as A100, H100), the following:
```sh
docker build -t linc_image:v1.0 .
docker run -itd --gpus=all --network=host --name=mcs linc_image:v1.0 /bin/bash
docker exec -it mcs /bin/bash
```
In the NGC container, we first install our drl-framework.
```sh
conda create --name mcs python=3.9 --yes && source activate mcs
cd /workspace/movingpandas && python setup.py develop && cd ..
git clone https://github.com/BIT-MCS/Awesome-Mobile-Crowdsensing.git && cd Awesome-Mobile-Crowdsensing && pip install -e .
```
We recommend you do the following unittests to make sure the whole simulation and training architecture can run successfully.
```sh
python -m warp_drive.utils.unittests.run_unittests_pycuda
python -m warp_drive.utils.unittests.run_trainer_tests
python envs/crowd_sim/run_cpu_gpu_env_consistency_checks.py
```

Now you can start our simulation and baseline algorithms.
[Developing]
Currently, actual image used cannot be built with Dockerfile (because additional packages are needed).
we will update the Dockerfile to make it more customizable when time is allowed.
## Install Black Box Image

To have a glimpse of the framework,
We also provide a black box image for you to run our simulation and baseline algorithms.
```sh
# pull the image from aequatiospace directly, which is ready-to-use
docker pull aequatiospace/linc_image:v1.2.2
## QuickStart
Run random policy and debug the environment, and you will get a generated html file with randomly selected action:
```sh
python run_random_policy.py --plot_loop --moving_line --output_dir="./logs.html"
```
Train independent PPO as the baseline policies:
```sh
python train_rl_policy.py
```
Note, we should consider several things before running and debugging with the container
- We need to expose SSH port via a custom port
- We need to mount the host's localtime to the container to avoid time zone issues (because network interface is no
  longer synced)
- We need to use the `--gpus=all` flag to enable GPU support
- We need to mount an external storage for the container to store the logs and checkpoints
  Following these requirements, we can run the command as follows:
```shell
### In your Server Host ###
# start the container with all special customizations
# set your own log and checkpoints storage here, please set your program's logging dir as well
# replace your favorite port here with any thing larger than 1024
# ray support to set shm-size, 30% of the RAM is recommended
sudo docker run -itd \
--gpus=all \
--name=mcs \
-p <your-favorite-port>:22 \
-v /etc/localtime:/etc/localtime:ro \
-v /home/liuchi/.ssh:/root/.ssh \
-v /tmp/docker:/tmp \
-v /data2/saved_data:/workspace/saved_data \
--shm-size=221gb \
aequatiospace/linc_image:v1.2.3

# enter the docker with terminal
sudo docker exec -it mcs /bin/zsh
### Inside Container ###
# restart ssh within the docker and quit
/etc/init.d/ssh restart
### Back to Host ###
# Now you can happily login from the container just like any server!
ssh root@localhost -p <your-favorite-port>
```
Run the trained RL policy (Currently not elegant)
```sh
python run_rl_policy.py
```
Note that our drl-framework is based on [warp-drive](https://github.com/salesforce/warp-drive), an extremely fast end-to-end MARL architecture on GPUs.

[Developing] Do auto-scale, and drl-framework will automatically determine the best block size and training batch size
to use. It will also determine the number of available GPUs and perform training on all the GPUs.
```sh
python warp_drive/trainer_pytiotoporch.py --env tag_continuous --auto_scale
```
## Roadmap
- [X] Finish Simple Air-Ground Collaborative Simulation for MCS
- [X] Finish CUDA implementation
- [X] Finish PPO baseline
- [X] Add mobile users as PoIs
- [X] Add RLlib wrapper to support more popular RL baselines
- [ ] Try to improve the PPO in warp-drive (currently so naive.)
- [ ] Add Charging Stations with alive-and-dead settings (currently the electricity is unlimited)
- [ ] Add macro stragies of mobile users as fixed PoIs
- [X] Add our proposed key metrics for [emergency response](https://github.com/BIT-MCS/DRL-UCS-AoI-Threshold), inspired
  by Age of Information (AoI)
- [ ] Add apis for using available actions
- [ ] Add more realistic uav PnC mechanism, e.g., PD controller and A* planner (RL cannot do everything with one DNN.
  Traditional methods are essential to achieve low-level control with collision avoidance)
- [ ] Add more realistic environment dynamics, e.g., [4G MIMO](https://github.com/BIT-MCS/DRL-freshMCS), [5G NOMA](https://github.com/BIT-MCS/hi-MADRL)
- [ ] To be continued...