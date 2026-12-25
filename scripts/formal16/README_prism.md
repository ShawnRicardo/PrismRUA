# 双机 16×L20 PRISM

入口复用 `Fast-RUA/rl/scripts/run_rl_libero_prism.sh`。默认各节点 8 卡，`BATCH=128`、`N=8`、`FSDP=8`、`SP=4`、`TP=1`、`STEPS=30`、`SAVE_FREQ=5`。两节点各提供 32 个 LIBERO slot，各自启动一个本地 SAM3。验证数据继续使用官方 LIBERO 划分，PRISM 的验证轨迹关闭额外物理遥测。

| 配置 | 环境变量 |
|---|---|
| 原生 GRPO 对照 | `PRISM_ESTIMATOR=grpo PRISM_PROFILE=core` |
| PRISM | `PRISM_ESTIMATOR=prism PRISM_PROFILE=core` |
| PRISM+ | `PRISM_ESTIMATOR=prism PRISM_PROFILE=plus` |
| 对称裁剪消融 | `PRISM_PROFILE=ppo` 可搭配 GRPO 或 PRISM |

两台机器进入同一共享 checkout，使用同一个 EFS 运行目录。设置 `FORMAL16_HEAD_IP`、`FORMAL16_WORKER_IP` 为两台已分配机器的私网 IPv4。默认 Ray 端口为 `23916`、SAM3 为 `28416`、网卡为 `eth0`、每节点声明 96 CPU。对应变量为 `FORMAL16_RAY_PORT`、`FORMAL16_SAM3_PORT`、`NCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME`、`FORMAL16_CPUS_PER_NODE`，修改时两端一致。

1. Head 上先执行 `bash scripts/formal16/run_prism.sh "$RUN" compose`。这个命令只生成并校验 Hydra 配置。
2. Head 和 worker 分别执行 `bash scripts/formal16/node_prism.sh "$RUN" 0` 和 `bash scripts/formal16/node_prism.sh "$RUN" 1`，各自保持进程运行。节点入口检查 8 张 L20、CUDA kernel 和 CPU 渲染，随后启动 Ray、SAM3 和显存采样。Head 创建的 Ray 认证文件通过共享运行目录供 worker 读取。
3. 使用与 `compose` 相同的参数，在 head 执行 `bash scripts/formal16/run_prism.sh "$RUN" train`。启动器核验两个节点和 16 张卡的资源注册。
4. 用 `bash scripts/formal16/run_prism.sh "$RUN" status` 查看 `SETUP_AND_STATUS_prism.md`。双步冒烟使用独立运行目录并设置 `STEPS=2 SAVE_FREQ=1 BATCH=4`，可以加 `status --require-smoke` 校验更新和 checkpoint。跨机 NCCL 可在启动服务前，用现有 `check.py` 和 `torchrun` 在两端检查 16 进程 all-reduce。

`RUN` 须为 `WORK_DIR/runs` 下的绝对路径。每个训练尝试使用独立目录。可先在未分配双机的环境中做配置检查，正式启动前用实际地址重新 compose。CPU 渲染默认复用已验证的 Mesa 软件渲染环境，可通过 `RUA9B_MESA_DIR` 指定。同一轮 compose 和 train 可通过相同的 `--override KEY=VALUE` 执行 PRISM 消融。
