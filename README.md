# PrismRUA

Fast-RUA 训练与评测工程，包含 PRISM、GRPO 对照、双机启动脚本和测试。算法说明见 [PRISM.md](PRISM.md)，实际运行参数以启动脚本和配置为准。

## 9B 双机训练

参见 [启动说明](scripts/formal16/README_prism.md)。本次运行使用 PRISM_ESTIMATOR=prism、PRISM_PROFILE=core、STEPS=50、BATCH=128、N=8、SAVE_FREQ=5。先在两台机器配置共享路径、环境与通信地址，再执行 compose 校验。历史脚本中的 /srv/team 和 192.0.2.x 是示例值。

## 外部资源

env.sh 从脚本位置定位工程。请按部署环境配置 models、datasets、envs、cache、tmp、runs、logs 与 packages。代码快照不含权重、数据集、虚拟环境、训练输出、集群凭据或 Git 历史。原部署中以下路径是本地软链接，按需在目标机器重建。

- Fast-RUA/work 指向工程根目录，Fast-RUA/checkpoints 指向 models，Fast-RUA/runs 指向 runs。
- Fast-RUA/harness 下的 .bench-data、.venvs、checkpoints、logs、results 分别指向 datasets、envs、models/sam3、logs、runs/harness。
- compat/usr/local/cuda-13.0 指向 envs/cuda13。eval_9b_robolab/RoboLab 指向单独安装的 RoboLab。

上游说明、许可和补丁见 Fast-RUA 及其 3rdparty 目录。
