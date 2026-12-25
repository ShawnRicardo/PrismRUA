# PrismRUA · 9B 双机实验导航

腾讯云共享项目 `team/1/code/1216/PrismRUA/`。DaXiang 同步的 32 项为增量文件，基线、PRISM 和 PRISM+ 使用同一个工程。此页只做索引，不会启动作业。

## 先选实验

| 目的 | 入口 | 如何区分 |
|---|---|---|
| 对照历史 9B 训练 | [原始双机配置](scripts/formal16/config) | 原 [run.sh](scripts/formal16/run.sh) 用于前 30 步，[resume44_9](scripts/resume44_9/) 用于旧实验续训 |
| 在新流程里做 GRPO 对照 | [run_prism.sh](scripts/formal16/run_prism.sh) | PRISM_ESTIMATOR=grpo，PRISM_PROFILE=core |
| PRISM | 同一新入口 | PRISM_ESTIMATOR=prism，PRISM_PROFILE=core，默认值 |
| PRISM+ | 同一新入口 | PRISM_ESTIMATOR=prism，PRISM_PROFILE=plus |

新流程里的 GRPO 对照与历史运行要分开记录。检查配置时务必显式指定 compose，省略模式会默认进入 train。双机启动说明见 [README_prism.md](scripts/formal16/README_prism.md)。

## 只看这几处就能找到主要改动

- [config_prism](scripts/formal16/config_prism) 定义批量和并行参数。[launch_prism.py](scripts/formal16/launch_prism.py) 选择 9B 模型、LIBERO 配置和损失参数。虽然下游复用 27B 目录里的通用脚本，这次配置指向 Fast-RUA-9B-SFT。
- [advantages_prism.py](Fast-RUA/src/fast_rua/trainer/advantages_prism.py) 为各阶段和决策分配学习信号。
- [replay_buffer_prism.py](Fast-RUA/src/fast_rua/trainer/replay_buffer_prism.py) 继承原 replay_buffer.py，管理历史成功轨迹和替换条件。
- [trainer_prism.py](Fast-RUA/src/fast_rua/trainer/trainer_prism.py) 复用原 trainer.py 的训练类，处理截断掩码和回放轨迹的旧策略概率。两组原文件都要保留。
- 两份 grpo_9b_status_prism.py 分别读取单机和双机日志。腾讯云双机用 scripts/formal16/ 下的版本。

## 已完成的检查

[检查目录](../../../runs/1216/prism-plus-check-iBV0jLSP/) 中的 compose/compose-settings_prism.json 记录了 plus、16 卡、BATCH=128、N=8、STEPS=30。tests.log 记录了 8 项 CPU 测试，含 FIFO 回放。配置及测试退出码均为 0，未做双机 GPU 实跑。这里的 30 步是配置值，不代表已执行 30 步。

检查目录中的 src/ 是当次校验快照，不要在里面改代码。日常只编辑本页所在的 PrismRUA 工程。权重、数据和环境仍沿用各自 1216 目录。

## 32 项增量文件


### 双机部署与说明（10）

- [scripts/formal16/README_prism.md](scripts/formal16/README_prism.md)
- [scripts/formal16/check_9b_node_prism.py](scripts/formal16/check_9b_node_prism.py)
- [scripts/formal16/config_prism](scripts/formal16/config_prism)
- [scripts/formal16/gpu_9b_prism.py](scripts/formal16/gpu_9b_prism.py)
- [scripts/formal16/grpo_9b_status_prism.py](scripts/formal16/grpo_9b_status_prism.py)
- [scripts/formal16/launch_prism.py](scripts/formal16/launch_prism.py)
- [scripts/formal16/node_prism.sh](scripts/formal16/node_prism.sh)
- [scripts/formal16/qwen3_5_9b_prism.sh](scripts/formal16/qwen3_5_9b_prism.sh)
- [scripts/formal16/run_prism.sh](scripts/formal16/run_prism.sh)
- [scripts/formal16/verify_9b_config_prism.py](scripts/formal16/verify_9b_config_prism.py)

### 单机与 A800 入口（5）

- [scripts/grpo_9b_status_prism.py](scripts/grpo_9b_status_prism.py)
- [scripts/launch_9b_prism.py](scripts/launch_9b_prism.py)
- [scripts/run_grpo_9b_a800_4gpu_prism.sh](scripts/run_grpo_9b_a800_4gpu_prism.sh)
- [scripts/run_grpo_9b_libero_all_prism.sh](scripts/run_grpo_9b_libero_all_prism.sh)
- [scripts/verify_9b_config_prism.py](scripts/verify_9b_config_prism.py)

### 算法、配置与采样环境（10）

- [Fast-RUA/src/fast_rua/agent_loop/config_prism.yaml](Fast-RUA/src/fast_rua/agent_loop/config_prism.yaml)
- [Fast-RUA/src/fast_rua/configs/training_prism.yaml](Fast-RUA/src/fast_rua/configs/training_prism.yaml)
- [Fast-RUA/src/fast_rua/envs/rua_harness/env_prism.py](Fast-RUA/src/fast_rua/envs/rua_harness/env_prism.py)
- [Fast-RUA/src/fast_rua/envs/rua_harness/libero_gso_prism.py](Fast-RUA/src/fast_rua/envs/rua_harness/libero_gso_prism.py)
- [Fast-RUA/src/fast_rua/envs/rua_harness/native_loop_prism.py](Fast-RUA/src/fast_rua/envs/rua_harness/native_loop_prism.py)
- [Fast-RUA/src/fast_rua/trainer/advantages_prism.py](Fast-RUA/src/fast_rua/trainer/advantages_prism.py)
- [Fast-RUA/src/fast_rua/trainer/main_prism.py](Fast-RUA/src/fast_rua/trainer/main_prism.py)
- [Fast-RUA/src/fast_rua/trainer/replay_buffer_prism.py](Fast-RUA/src/fast_rua/trainer/replay_buffer_prism.py)
- [Fast-RUA/src/fast_rua/trainer/runner_prism.py](Fast-RUA/src/fast_rua/trainer/runner_prism.py)
- [Fast-RUA/src/fast_rua/trainer/trainer_prism.py](Fast-RUA/src/fast_rua/trainer/trainer_prism.py)

### 仿真服务和会话（2）

- [Fast-RUA/harness/src/rua_harness/benches/libero/server_prism.py](Fast-RUA/harness/src/rua_harness/benches/libero/server_prism.py)
- [Fast-RUA/harness/src/rua_harness/benches/libero/session_prism.py](Fast-RUA/harness/src/rua_harness/benches/libero/session_prism.py)

### 算法和回放测试（2）

- [Fast-RUA/tests/test_golden_prism.py](Fast-RUA/tests/test_golden_prism.py)
- [Fast-RUA/tests/test_replay_prism.py](Fast-RUA/tests/test_replay_prism.py)

### 共用训练入口（2）

- [Fast-RUA/examples/models/qwen3_8_27b/train/run_stage1_prism.sh](Fast-RUA/examples/models/qwen3_8_27b/train/run_stage1_prism.sh)
- [Fast-RUA/rl/scripts/run_rl_libero_prism.sh](Fast-RUA/rl/scripts/run_rl_libero_prism.sh)

### 算法设计（1）

- [PRISM.md](PRISM.md)
