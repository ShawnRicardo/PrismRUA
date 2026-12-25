# L20 双机 9B 两步验证

入口只用于全局 Batch 8、每组 8 条轨迹、2 步，每步保存。L20-3 为 rank 0，L20-2 为 rank 1。共享目录下每次用全新的 runs/d16-XXXXXXXX。各节点均需先检查 8 卡空闲，核对两台的私网地址及端口可用，禁止与其他任务共用 GPU。

1. 两机分别加载 env.sh 及 VERL_ENV/bin，设置 NCCL_SOCKET_IFNAME=eth0、GLOO_SOCKET_IFNAME=eth0。分别用 python -m torch.distributed.run --nnodes 2 --node_rank "$r" --nproc_per_node 8 --master_addr 192.0.2.1 --master_port 29716 scripts/dual1216/check.py，确认两端成功。再用不同 RUA9B_RUN_DIR 运行 bash scripts/run_grpo_9b_libero_all.sh preflight。
2. 在 L20-3 的项目根目录设置 v=$(mktemp -d "$PWD/runs/d16-XXXXXXXX")，D=$PWD/scripts/dual1216。将两端本次预检生成的 node-preflight.json 分别复制到 "$v/node0.json" 和 "$v/node1.json"，再将 node0.json 复制到 "$v/node-preflight.json"。执行 (source "$D/config" "$v"; python "$D/launch.py" train --compose) 并确认通过。用 (umask 077; openssl rand -hex 32 | tr -d '\n' > "$v/.ray-token") 创建临时令牌。
3. 两机用同一 v 和 D。先在 L20-3 执行 bash "$D/node.sh" "$v" 0，等 Ray 头节点就绪后在 L20-2 执行 bash "$D/node.sh" "$v" 1。保留这两个终端，在 L20-3 另一终端执行 bash "$D/run.sh" "$v"。脚本检查集群资源，启动试跑并校验分片。正常结束后两个节点均会自动退出本次服务。若启动中断，仅对本次运行目录 touch "$v/stop"，确认两端已退出再清理本次令牌。
4. 查看 outer.log（如重定向）、driver.log、progress.log、metrics_*.jsonl 和 ckpt。gpu0.csv 对应 L20-3，gpu1.csv 对应 L20-2。每个检查点包含 8 个模型分片、8 个优化器分片、16 个进程状态。未测试断点恢复。
