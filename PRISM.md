# PRISM: Physics-Gated Request-Isolated Stage-Wise Multi-Turn Policy Optimization

> **算法简称**：**`PRISM`**（棱镜）  
> **全称**：**P**hysics-gated **R**equest-**I**solated **S**tage-wise **M**ulti-turn Policy Optimization  
> **核心隐喻与机制**：原始 GRPO 将一条长达数十轮的机器人交互轨迹视为一束不可拆分的单色光（只给终局一个 `0/1` 标量广播到所有 token，遇全 `0` 组则彻底黑暗无梯度）。**`PRISM` 无需训练任何神经网络 Critic**，直接利用仿真器训练期确定性的物理里程碑与 Python 沙盒执行日志，将单条多轮轨迹折射拆解为 **「Episode 完成质量层 + Stage 入段门控层 + Request 四路执行层（含单 Cell 报错行级切分）」** 的精细信用光谱。  
> **适用基座与仓库**：`Fast-RUA-9B-SFT`（Code-as-Policy 架构），工作目录 `DaXiang:/srv/team/code/1216/PrismRUA`（进入先执行 `source env.sh`）。

---

## 1. 交互数据结构与训练/测试边界契约

### 1.1 多轮轨迹张量结构
对同一初始场景 $s_0 = (\text{suite}, \text{task\_id}, \text{trial\_id})$，策略 $\pi_{\theta_{\text{old}}}$ 采样一组 $N=8$ 条完整轨迹 $\{\tau_1, \dots, \tau_8\}$：
- 单条轨迹 $\tau_i$ 包含 $T_i \le 60$ 轮 **VLM Request**（对应 `turn` $t = 1, \dots, T_i$），总物理控制步上限为 $520$ 步，总响应 token 上限 `MAX_RESPONSE = 20480`。
- 在第 $t$ 轮 Request 中：
  - VLM 生成一段回复 $u_{i,t} = (\text{reasoning}_{i,t}, \text{python\_cell}_{i,t})$，其在整条序列中的 policy token 下标集合记为 $\mathcal{I}_{i,t}$（这些位置 `response_mask = 1`）；
  - 若单个 `python_cell` 内包含多行语句，按换行/AST 可进一步定位到第 $l$ 行开始的子区间 $\mathcal{I}_{i,t,\ge l} \subseteq \mathcal{I}_{i,t}$；
  - `RuaHarness` 沙盒执行代码后返回文本输出与双相机 RGB 图像（`agentview`, `wrist`），环境观测 token 一律 `response_mask = 0`，不参与策略梯度回传。

### 1.2 零信息泄露契约（Asymmetric Training, Blind Evaluation）
- **训练期（Post-Rollout Advantage Computation）**：允许读取 MuJoCo 内部物理状态、LIBERO BDDL 原子谓词真值及 `cells.jsonl` 执行诊断日志，仅用于计算每个 token 的标量优势 $\hat{A}_{i,t,\tau}$。
- **推理与评测期（Rollout / Validation / LIBERO-PRO / 真机）**：VLM 输入上下文严格保持与原生 `Fast-RUA` 完全一致（仅含初始任务指令、双相机 RGB 图和标准工具文本输出），**零特权信息输入、零推理延迟增加**。

---

## 2. 每轮 Request 结束后采集的 6 个确定性信号

在每轮 Python Cell 执行完毕的时刻 $t \in \{1, \dots, T_i\}$，由仿真器进程与 `RuaHarness` 记录以下 6 项确定性遥测（封装为 `turn_telemetry[t]`）：

1. **LIBERO BDDL 原子子目标布尔向量** $\mathbf{g}(t) = [g_1(t), \dots, g_M(t)] \in \{0, 1\}^M$：
   - LIBERO `BDDLBaseDomain._check_success()` 本质是对 `parsed_problem["goal_state"]` 中 $M$ 个原子谓词（如 `In(obj, region)`, `On(obj, target)`, `Open(drawer)`, `Close(drawer)`, `TurnOn(stove)`）求逻辑合取；
   - 在每轮结束时逐一评估各原子谓词真值，且当 $\prod_{m=1}^M g_m(t) == 1$ 时严格等价于官方终局成功 `verdict == success`。
2. **任务关联刚体位移** $\Delta p_o(t) = \|p_o(t) - p_o(0)\|_2$（单位：m，有效移动阈值 $\theta_{\text{pos}} = 0.05\text{ m}$）。
3. **任务关联铰接关节变化量**：滑动关节位移 `slide_m`（阈值 $\theta_{\text{slide}} = 0.03\text{ m}$）与转动关节角度 `hinge_rad`（阈值 $\theta_{\text{hinge}} = 0.15\text{ rad}$）。
4. **夹爪夹持与滑脱状态**：
   - `holding(t) ∈ {True, False}`：闭合夹爪后是否真实稳定夹持目标刚体；
   - `dropped(t) ∈ {True, False}`：本轮运动开始前持物，运动途中或结束时物体滑脱掉落（对应日志中 `dropped` / `held slipped out`）。
5. **本轮消耗的物理控制步数** $\Delta s_t = s(t) - s(t-1) \ge 0$：
   - $\Delta s_t == 0$：本轮未发生任何机械臂物理运动（纯只读感知调用，或代码在调物理动作前即抛异常）；
   - $\Delta s_t > 0$：本轮实际驱动了机械臂。
6. **本轮沙盒与运动异常标签**：
   - `has_code_err(t)`：Python 解释器抛出运行时/语法异常（`SyntaxError`, `NameError`, `IndexError`, `ValueError`, `TypeError` 等，**排除**物理步耗尽触发的正常终止信号 `EpisodeOver`）或未解析出合法工具调用（`invalid_action`），同时记录报错起始行号 `err_line`（若有）；
   - `has_phys_anom(t)`：`goto` 返回碰撞/不可达 `BLOCKED`、执行闭爪动作后 `holding(t) == False`（即 `empty_grasp` 空抓）、或 `dropped(t) == True`；
   - `query_sig(t)`：当 $\Delta s_t == 0$ 且无报错时，规范化记录本轮只读调用的函数名与核心参数签名（如 `[("find", "agentview", "caddy")]`），用于判定相邻轮次是否陷入完全重复的死循环查询；
   - `called_finish`（整轨级）：轨迹终止前模型是否显式发出了完成指令。

---

## 3. `PRISM` 优势计算完整四步流水线

对同一初态下的 $N=8$ 条轨迹，按 **Step A → Step B → Step C → Step D** 顺序纯确定性计算所有 policy token 的优势值。

### Step A：顺风局门控的 Episode-level 质量优势 $A_i^{\text{ep}}$

**设计目的**：在简单或已掌握初态出现“8 条全成功（全 1 组）”时避免方差归零，进一步压低报错率与冗余轮数；同时在低胜率难题（成功数 $< N/2$）上**关闭**质量扣分，避免吓退长程探索。

1. 计算本组原始终局成功均值：
   $$\bar{R}^{\text{raw}} = \frac{1}{N}\sum_{j=1}^N R_j, \qquad R_j \in \{0, 1\}$$
2. 计算每条轨迹的整轨质量分 $Q_i \in [0, 1]$：
   - 若 $R_i == 0$（未完成任务）：
     $$Q_i = 0.0$$
   - 若 $R_i == 1$ 且 $\bar{R}^{\text{raw}} < 0.5$（攻坚期，不扣效率分）：
     $$Q_i = 1.0$$
   - 若 $R_i == 1$ 且 $\bar{R}^{\text{raw}} \ge 0.5$（顺风期，拉开完成质量）：
     $$Q_i = 1.0 - \min\!\Big(0.25,\; c_{\text{err}}\cdot N_{\text{code\_err}, i} + c_{\text{anom}}\cdot N_{\text{phys\_anom}, i} + c_{\text{turn}}\cdot (T_i - T_{\min})\Big) - c_{\text{fin}}\cdot \mathbb{I}[\neg \text{called\_finish}_i]$$
     默认系数：$c_{\text{err}} = 0.04$，$c_{\text{anom}} = 0.03$，$c_{\text{turn}} = 0.005$，$c_{\text{fin}} = 0.05$，$T_{\min} = \min_{j: R_j=1} T_j$。
3. 采用 **Score Centering（不除以标准差 $\sigma$）** 计算整轨优势（防止 7 败 1 胜时极小标准差放大梯度噪声）：
   $$A_i^{\text{ep}} = Q_i - \frac{1}{N}\sum_{j=1}^N Q_j$$

---

### Step B：Stage-level 离散物理关卡编译与“入段门控”优势 $A_{i,k}^{\text{stage}}$

**设计目的**：彻底解决长程任务“8 条终局全 0 白跑”，并严格阻断后半程失误对前半程已掌握动作的负梯度连坐。

#### B.1 自动关卡序列 $(m_1, m_2, \dots, m_K)$ 定义
根据任务 BDDL 的原子子目标个数 $M$ 自动构建（无需手写单任务连续距离权重）：
- **单子目标任务（$M = 1$，共 $K = 3$ 关）**：
  - $m_1$（首次有效捕获/触动）：对任务目标刚体首次实现 `holding == True`，或对目标铰接机构产生超过半阈值（$0.5\,\theta_{\text{slide}}$ / $0.5\,\theta_{\text{hinge}}$）的关节运动；
  - $m_2$（实质状态推进）：目标刚体位移 $\Delta p_o > 0.05\text{ m}$（提离原位）或目标关节跨过完整阈值（$\theta_{\text{slide}}$ / $\theta_{\text{hinge}}$）；
  - $m_3$（终局达成）：BDDL 终局谓词 $g_1 == 1$。
- **多子目标复合任务（$M \ge 2$，主要为 `LIBERO-Long`，共 $K = 2M$ 关）**：
  - 对存在物理先后顺序的串联子目标（如“放碗入抽屉 + 关抽屉”或“开炉灶 + 放摩卡壶”），按子目标达成顺序依次设置 `交互/抓持前驱关` 与 `BDDL 子目标达成关`；
  - 对无物理先后依赖的并列子目标（如“把汤罐和番茄酱都放进篮子”），采用**集合计数里程碑**：
    - $m_1$：至少抓稳过 1 个目标物体；
    - $m_2$：已完成 BDDL 原子子目标数 $\sum_{m=1}^M g_m \ge 1$；
    - $m_3$：在 $\sum g_m \ge 1$ 基础上抓稳剩余未完成目标物体（或推进第 2 个机构）；
    - $m_4$：已完成 BDDL 原子子目标数 $\sum_{m=1}^M g_m == M$（终局成功）。
- **硬性不变量**：对所有 40 个 LIBERO 任务，最后一关 $m_K$ 必须 100% 恒等于环境官方 `verdict == success`。

#### B.2 Request 轮次到关卡区间 $B_{i,k}$ 的归属
- 设 $T_{i,0} = 0$。对每一关 $k \in \{1, \dots, K\}$，按顺序寻找轨迹 $i$ 在达成 $m_{k-1}$ 之后首次达成 $m_k$ 的轮次：
  $$T_{i,k} = \min\big\{t \ge T_{i,k-1} \;\big|\; m_k \text{ 在轮 } t \text{ 结束时为 True}\big\}$$
  （若同一轮一次性连跨两关，允许 $T_{i,k} = T_{i,k-1}$，此时中间空区间不含独立轮次，当前轮归属最高达成关）。
- 若 $T_{i,k}$ 存在，则攻克第 $k$ 关的轮次区间为：
  $$B_{i,k} = \{t \in \mathbb{Z} \mid T_{i,k-1} < t \le T_{i,k}\}, \qquad R_{i,k} = 1$$
- 设轨迹 $i$ 卡住的首个未达成关卡为 $k_{\text{fail}}$（即完成了 $m_{k_{\text{fail}}-1}$，直到 $T_i$ 结束仍未达成 $m_{k_{\text{fail}}}$）：
  - 剩余所有轮次全部归入失败区间：$B_{i, k_{\text{fail}}} = \{t \mid T_{i, k_{\text{fail}}-1} < t \le T_i\}$，且 $R_{i, k_{\text{fail}}} = 0$；
  - 对于更后面的未到达关卡 $k > k_{\text{fail}}$：$B_{i,k} = \varnothing$，轨迹 $i$ 不具有入段资格。
- **中途滑脱重试细节**：若轨迹在 $T_{i,2}$ 已通过 $m_2$，在第 $t > T_{i,2}$ 轮去往目标途中发生 `dropped(t) == True`，随后重新抓起并在 $T_{i,3}$ 达成 $m_3$，则 $T_{i,2}+1 \dots T_{i,3}$ 整体归属 $B_{i,3}$（掉落轮在 Step C 单独记过，不回退篡改已通关的 $m_1, m_2$ 历史）。

#### B.3 入段门控（Entered-Stage Gating）组内优势计算
对每一关 $k \in \{1, \dots, K\}$，定义**入段子群** $\mathcal{G}_k$ 为真正闯过了前一关的所有轨迹：
$$\mathcal{G}_1 = \{1, \dots, N\}, \qquad \mathcal{G}_k = \{i \in \{1, \dots, N\} \mid R_{i, k-1} == 1\} \quad (k \ge 2)$$
若 $|\mathcal{G}_k| \ge 2$，仅在子群 $\mathcal{G}_k$ 内部做 Score Centering：
$$\mu_k = \frac{1}{|\mathcal{G}_k|} \sum_{i \in \mathcal{G}_k} R_{i,k}, \qquad A_{i,k}^{\text{stage}} = R_{i,k} - \mu_k \quad (i \in \mathcal{G}_k)$$
（若 $|\mathcal{G}_k| \le 1$，只有至多 1 条轨迹走到该关，无法组内相对比较，设 $A_{i,k}^{\text{stage}} = 0$，由整轨 $A_i^{\text{ep}}$ 或 Step B.4 回放池提供信号。）

#### B.4 全阶段零方差兜底（Per-Task FIFO Replay Anchor）
- 若某组 8 条轨迹在所有关卡以及整轨质量分上方差全为 `0`（最典型情况：8 条轨迹连第 1 关 $m_1$ 都全部失败，$R_{i,1} \equiv 0$）：
  - 查询该初始状态 `(suite, task_id, trial_id)` 对应的 **Per-Task FIFO 成功轨迹缓存池**（容量 $C=4$，在线训练期间每当采到成功轨迹即按 FIFO 推入最新样本并淘汰最旧样本）；
  - 若缓存池非空：取出最近 1 条缓存成功轨迹 $\tau^+$，替换当前全 0 组中随机 1 条失败轨迹，重新执行 Step A–D 计算优势（此时 $\mu_1 \ge 1/8$，整组 7 条真实失败轨迹与 1 条正样本立即获得有效对比梯度，彻底避免白跑丢弃）；
  - 若缓存池为空（该初态自训练开始从未成功过，且无任何代码报错差异）：才将该组按原逻辑过滤跳过。

---

### Step C：Request-level 四路确定性执行路由 $A_{i,t}^{\text{req}}$

**设计目的**：针对 Code-as-Policy 同一物理阶段内混杂**“只读感知轮、代码报错轮、物理失误轮、正常运动轮”**的独有特性，无需 GAE 反传，直接按第 $t \in B_{i,k}$ 轮的执行标签分流赋值。

对属于区间 $B_{i,k}$ 的第 $t$ 轮 Request（其所属关卡阶段优势为 $A_{i,k}^{\text{stage}}$）：

1. **路由 1：代码语法或工具调用异常轮（`has_code_err(t) == True`）**
   - **规则**：无论本关 $m_k$ 最终成功还是失败，报错轮**强制锁定固定负优势**，既不蹭成功关的正分，也不拖累其他正常轮：
     $$A_{i,t}^{\text{req}} = -\alpha_{\text{code}} \qquad (\text{默认 } \alpha_{\text{code}} = 0.30)$$
   - **单 Cell 多语句行级切分（Sub-Cell Span Localization）**：
     若该 Python Cell 内在报错前已成功执行了部分有效语句（即 `err_line > 1` 且前面已有无错 `calls` 返回），将 token 集合 $\mathcal{I}_{i,t}$ 在 `err_line` 对应字符偏移处一分为二：
     - 报错行之前的无错语句前缀 token（含对应简短 reasoning）：优势置 `0.0`；
     - 从报错行起始到该轮末尾的 token $\mathcal{I}_{i,t,\ge \text{err\_line}}$：优势置 `-0.30`。

2. **路由 2：纯只读感知轮（`has_code_err(t) == False` 且 $\Delta s_t == 0$）**
   - 即本轮仅调用了 `look / find / measure / to_world / state` 等观察测距函数：
   - **若本关成功（$A_{i,k}^{\text{stage}} \ge 0$）**：该观察为后续成功动作提供了有效空间信息，正常共享阶段正优势：
     $$A_{i,t}^{\text{req}} = A_{i,k}^{\text{stage}}$$
   - **若本关失败（$A_{i,k}^{\text{stage}} < 0$）**：判定是否与上一轮构成**连续重复查询**（`query_sig(t) == query_sig(t-1)`）：
     - **非重复的正常观察**：**免除负分连坐**，设 $A_{i,t}^{\text{req}} = 0.0$（保护必要的看图与测距行为，同时因不给额外正分，杜绝模型靠无限看图刷分）；
     - **连续重复死循环观察**：照常承受全额阶段负优势，$A_{i,t}^{\text{req}} = A_{i,k}^{\text{stage}}$。

3. **路由 3：发生物理异常的动作轮（`has_code_err(t) == False`, $\Delta s_t > 0$, `has_phys_anom(t) == True`）**
   - 即本轮触发了 `empty_grasp`、`BLOCKED` 或 `dropped`：
   - **若本关最终失败（$A_{i,k}^{\text{stage}} < 0$）**：它是搞砸本关的直接物理动作，放大惩罚系数 $\gamma_{\text{anom}} = 1.5$：
     $$A_{i,t}^{\text{req}} = 1.5 \cdot A_{i,k}^{\text{stage}}$$
   - **若本关在后续轮次成功纠错并通关（$A_{i,k}^{\text{stage}} \ge 0$）**：失误的这一轮给轻微负提醒（不奖励空抓/碰壁本身），把正优势留给后面的恢复动作轮：
     $$A_{i,t}^{\text{req}} = -\alpha_{\text{recover\_warn}} \qquad (\text{默认 } 0.05)$$

4. **路由 4：正常物理执行轮（`has_code_err(t) == False`, $\Delta s_t > 0$, `has_phys_anom(t) == False`）**
   - 原样继承所属关卡优势：
     $$A_{i,t}^{\text{req}} = A_{i,k}^{\text{stage}}$$

---

### Step D：Token 优势合成与 Policy Gradient Loss

#### D.1 合成每轮最终优势 $\hat{A}_{i,t}$
将阶段/请求优势 $A_{i,t}^{\text{req}}$ 与权重 $\beta_{\text{ep}} = 0.5$ 的整轨质量优势 $A_i^{\text{ep}}$ 合成，并守住两条防污染边界：
1. 代码报错部分（路由 1）永远锁死负分 `-0.30`，即使整轨最终成功（$A_i^{\text{ep}} > 0$）也绝不把正的 $A_i^{\text{ep}}$ 加到报错代码上；
2. 失败关内被免责的正常只读感知轮（路由 2 中 $A_{i,t}^{\text{req}} = 0.0$ 的轮次），若整轨失败（$A_i^{\text{ep}} < 0$），同样不叠加负的 $A_i^{\text{ep}}$，保持严格 `0.0` 免责。

写成统一闭式：
$$\hat{A}_{i,t} = \begin{cases}
-0.30, & \text{路由 1（代码报错 Span）} \\
0.0, & \text{路由 2 免责只读轮 且 } A_i^{\text{ep}} \le 0 \\
A_{i,t}^{\text{req}} + \beta_{\text{ep}} \cdot A_i^{\text{ep}}, & \text{其余所有情况}
\end{cases}$$
随后将 $\hat{A}_{i,t}$ 广播给该轮（或对应代码子区间）内的每个 policy token $\tau \in \mathcal{I}_{i,t}$。

#### D.2 训练目标函数（支持分阶段开关消融）
- **第一阶段（纯 `PRISM` 核心优势验证）**：保持与原生 `Fast-RUA` 完全相同的 `verl` loss 底座（`token-mean`、对称 `clip = 0.2`、`lr = 1e-6`、`use_kl_loss = false`），仅把整轨统一优势张量替换为上述逐 token 的 $\hat{A}_{i,t,\tau}$，确保单变量干净验证 `PRISM` 信用分配的真实增益。
- **第二阶段（开启去偏底座开关 `PRISM+`）**：
  $$\mathcal{L}_{\text{PRISM+}}(\theta) = -\frac{1}{|\mathcal{B}| \cdot L_{\text{const}}} \sum_{i \in \mathcal{B}} \mathbb{I}[\neg \text{truncated}_i] \sum_{t=1}^{T_i} \sum_{\tau \in \mathcal{I}_{i,t}} \min\!\Big(r_{i,t,\tau}(\theta)\hat{A}_{i,t,\tau},\; \text{clip}\big(r_{i,t,\tau}(\theta),\, 1-\varepsilon_{\text{low}},\, 1+\varepsilon_{\text{high}}\big)\hat{A}_{i,t,\tau}\Big)$$
  - 定长归一化常数 $L_{\text{const}} = 4096$（Dr. GRPO，消除失败长轨迹摊薄惩罚的长度偏置）；
  - 非对称裁剪 $\varepsilon_{\text{low}} = 0.20, \varepsilon_{\text{high}} = 0.28$（DAPO Clip-Higher）；
  - $\mathbb{I}[\neg \text{truncated}_i]$：触达 `MAX_RESPONSE = 20480` 被硬截断的轨迹整条屏蔽梯度（Overlong Filtering）。
- **第三阶段（可选高阶扩展插槽）**：
  1. **Request-level `GSPO-token`**：将逐 token 重要性比率 $r_{i,t,\tau}(\theta)$ 替换为第 $t$ 轮整轮序列几何平均比率 $s_{i,t}(\theta) = \text{sg}\!\left[\big(\prod_{\tau \in \mathcal{I}_{i,t}} r_{i,t,\tau}(\theta)\big)^{1/|\mathcal{I}_{i,t}|}\right] \cdot \frac{\pi_\theta(y_{i,t,\tau})}{\text{sg}[\pi_\theta(y_{i,t,\tau})]}$，稳住多 mini-batch off-policy 更新；
  2. **高方差阶段边界物理快照反事实基准（Physics-Checkpointed Anchor）**：仅对组内阶段通过率处于 $0.2 \le \mu_k \le 0.8$ 的卡脖子关卡，在刚跨过 $T_{i,k-1}$ 的干净 MuJoCo 快照处调用 `set_state` 原地展开 $K_{\text{fork}}=4$ 条短分支，用同快照真实续跑胜率 $\hat{V}(s_{T_{i,k-1}})$ 直接替换 Step B.3 中的阶段均值 $\mu_k$（其余公式完全不变）。

---

## 4. Golden Test Case（供单元测试核对数值）

任务：`libero_10` — `"put both the alphabet soup and the tomato sauce in the basket"`（并列双子目标，$K=4$ 关：$m_1$ 抓稳第 1 罐 $\to m_2$ 第 1 罐入篮 $\to m_3$ 抓稳第 2 罐 $\to m_4$ 双罐入篮）。  
设本组 $N=8$ 条轨迹**终局全败**（$R_j \equiv 0 \implies Q_j \equiv 0 \implies A_j^{\text{ep}} \equiv 0$；原生 Fast-RUA 此组直接报废，梯度全 `0`）。  
组内各关达成统计：
- $m_1$：$|\mathcal{G}_1|=8$，8 条全过 $\implies \mu_1 = 1.00$；
- $m_2$：$|\mathcal{G}_2|=8$，6 条过、2 条败 $\implies \mu_2 = 0.75$；
- $m_3$：$|\mathcal{G}_3|=6$，2 条过、4 条败 $\implies \mu_3 = 1/3 \approx 0.333$；
- $m_4$：$|\mathcal{G}_4|=2$，0 条过 $\implies \mu_4 = 0.00$。

考察轨迹 $\tau_1$（过了 $m_1, m_2$，失败于 $m_3$，共 10 轮）：

| Turn | 执行代码摘要与遥测信号 | 归属关卡 $k$ | 阶段优势 $A_{1,k}^{\text{stage}}$ | 命中路由 | 期望输出 $\hat{A}_{1,t}$ |
| :---: | :--- | :---: | :---: | :--- | :---: |
| 1 | `measure('soup'); look('agentview')` ($\Delta s=0$, 无错) | $m_1$ | $1 - 1.00 = 0.00$ | 路由 2（成功关只读） | **`0.000`** |
| 2 | `goto(soup, grip='close')` ($\Delta s=42$, `holding=True`, 过 $m_1$) | $m_1$ | $0.00$ | 路由 4（正常动作） | **`0.000`** |
| 3 | `goto(basket_low)` ($\Delta s=55$, `BLOCKED`, 物理异常) | $m_2$ | $1 - 0.75 = +0.25$ | 路由 3（异常但后续恢复） | **`-0.050`** |
| 4 | `goto(basket_high, grip='open')` ($\Delta s=38$, 正常入篮, 过 $m_2$) | $m_2$ | $+0.25$ | 路由 4（正常动作） | **`+0.250`** |
| 5 | `find('agentview', 'tomato sauce')` ($\Delta s=0$, 首次查询) | $m_3$ | $0 - 0.333 = -0.333$ | 路由 2（失败关非重复只读） | **`0.000`** |
| 6 | `find('agentview', 'tomato sauce')` ($\Delta s=0$, 连续重复查询!) | $m_3$ | $-0.333$ | 路由 2（失败关重复只读） | **`-0.333`** |
| 7 | `p = wm[0]` ($\Delta s=0$, 第 1 行即抛 `IndexError`) | $m_3$ | $-0.333$ | 路由 1（代码报错轮） | **`-0.300`** |
| 8–10 | `goto(sauce_wrong, grip='close')` ($\Delta s>0$, `empty_grasp`) | $m_3$ | $-0.333$ | 路由 3（失败关物理异常） | **`-0.500`** |

---

## 5. 给 Codex 的代码落点与实施路线（Implementation Hand-off）

### 5.1 0 号前提：Baseline 必须严格保持 Fast-RUA 官方原生行为
在实现和评测 `PRISM` 之前（或通过独立配置开关 `algorithm.adv_estimator=grpo` vs. `prism` 隔离）：
- **训练集与验证集**：已统一对齐为上游官方默认的 `Fast-RUA/src/fast_rua/envs/rua_harness/configs/libero_all_train.json`（4 套件 × 10 任务 × `trial 0–49` = 2,000 初态）和 `libero_all_val.json`（`trial 40–49`）（位于 `scripts/launch_9b.py` 与 `scripts/run_grpo_9b_libero_all.sh`）；
- **工程扫障**：先排查并修通 `runs/rl_9b_libero_all_a800/g4_bs16_n8_tp1` 中 `LiberoGsoEnv` 600s 启动超时问题，确保 `adv_estimator=grpo`（原生 Fast-RUA Baseline）与 `adv_estimator=prism` 共用完全相同的环境并发、采样温度、`N=8`、`enable_thinking=false` 与硬件配置。

### 5.2 `PRISM` 核心代码挂载位置（建议模块化新增，最小侵入现有代码）

1. **回合内逐轮物理与 BDDL 子目标遥测采集**：
   - 位置：`Fast-RUA/src/fast_rua/envs/rua_harness/env.py`（`RuaHarnessLiberoEnv`）及 `Fast-RUA/harness/src/rua_harness/benches/libero/progress.py`（已实现 `SceneProgress` 刚体/关节位移采集）；
   - 任务：在每轮 `step`（每个 Python Cell 执行完）时评估当前 LIBERO `env` 的 BDDL 原子谓词向量 $\mathbf{g}(t)$、目标刚体位移、关节位移、`holding/dropped`、$\Delta s_t$，连同 `cells.jsonl` 的错误/只读签名写入 episode 结果元数据（随 `output.extra_fields["rua_diagnostics"]` 返回 trainer）。

2. **Assistant Turn 与 Token Span 精确映射**：
   - 位置：`Fast-RUA/src/fast_rua/envs/rua_harness/native_loop.py`（`NativeRuaHarnessAgentLoop`）；
   - 任务：在构造多轮连续 token 流时，记录每一轮 assistant 回复 $t$ 在 `responses` 张量中的精确起止 token 区间 `(start_tok, end_tok)`（以及代码块的起止位置，支持按 `err_line` 切分），存入 `extra_fields["turn_token_spans"]`。

3. **全 0 组放行与 Per-Task FIFO 正样本缓存池**：
   - 位置：`Fast-RUA/src/fast_rua/trainer/replay_buffer.py`（`PearReplayBuffer`）与组过滤逻辑；
   - 任务：
     - 原生 DAPO 组过滤只看终局 `reward` 方差是否 $>0$；在 `PRISM` 模式下，将其改为：**只要组内存在任一物理阶段 $m_k$ 方差 $>0$、或整轨质量分 $Q_i$ 方差 $>0$、或存在代码报错轮差异，即判定为有效组予以保留**！
     - 同时在 `PearReplayBuffer` 内维护 `dict[initial_state_key, deque(maxlen=4)]` 缓存历史成功轨迹的训练张量，当遇到全阶段零方差组且池非空时执行单条替换注入。

4. **`PRISM` 优势估计器与去偏 Loss 开关**：
   - 位置：新建 `Fast-RUA/src/fast_rua/trainer/prism.py` 实现第 3 节全部纯函数逻辑，并在 `Fast-RUA/3rdparty/verl/src/verl/trainer/ppo/core_algos.py`（及 actor loss 聚合处）注册 `adv_estimator="prism"`；
   - 通过 Hydra 配置项控制各消融开关：
     - `prism.enable_stage_gating=true`
     - `prism.enable_request_routing=true`
     - `prism.enable_quality_margin=true`
     - `prism.enable_fifo_replay=true`
     - `prism.const_length_norm=4096`（Step 2 开启；Step 1 设为 `null` 对齐原生 `token-mean`）

### 5.3 Codex 实施与验收三步走
1. **Unit & Offline Audit（离线零成本必过门控）**：
   - 编写 `tests/test_prism_golden.py` 跑通第 4 节 Golden Test Case；
   - 在 LIBERO 全部 40 个任务上校验 BDDL 自动关卡编译器的终局关 $m_K$ 与 `_check_success()` 100% 等价；
   - 在 `runs/eval_9b_sft_libero10` 与 `runs/phase1_5_train_probe` 已有真实轨迹上离线运行 `prism.py`，打印各路由命中比例与原本全 0 组的阶段梯度激活率（要求激活率 $\ge 50\%$，且正常只读感知轮零负向误伤）。
2. **Smoke Test（2-Step 在线闭环）**：
   - 在 A800 / L20 上分别用 `adv_estimator=grpo` 和 `adv_estimator=prism` 跑 `BATCH=4, N=8, STEPS=2`，确认 `turn_token_spans` 与 `response_mask` 100% 对齐（任何 `response_mask == 0` 的环境 token 优势必须严格为 `0`），梯度与 loss 无 `NaN/Inf`，checkpoint 正常落盘。
3. **主实验与消融对比（官方 `libero_all_train.json` 2,000 初态）**：
   - 对比 `Native Fast-RUA GRPO` vs. `PRISM (Step 1)` vs. `PRISM+ (Step 2, +Dr.GRPO/Clip-Higher/Overlong)` 的 **LIBERO RL 训练成功率曲线**、**有效组保留率（全 0 白跑消除率）**、**单 step 采样墙钟耗时** 及 **`LIBERO-PRO` OOD 零样本成功率**。
