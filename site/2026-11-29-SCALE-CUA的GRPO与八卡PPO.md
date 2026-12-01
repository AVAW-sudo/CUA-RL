# SCALE-CUA 怎样做 RL，以及我们的八卡 PPO 怎样跑

2026-11-29。这里的 SCALE-CUA 指 THUDM 发布的 Qwen3-VL OSWorld 系列，项目固定在 `3929e2f`。论文的主实验、作者公开的示例 YAML、我们提交的 AIS 作业有三套参数。先分清它们，才能估算成本、解释实验结果。[论文附录 D](https://arxiv.org/html/2607.11185v1#A4) · [固定版本的训练示例](https://github.com/THUDM/SCALE-CUA/blob/3929e2fe364623153f2caa94ead71dc1aea50fb0/scalecua_rl/examples/training/configs/qw3vl_train_std.yaml)

12 月 1 日更新的排班列出了 GRPO、PPO 与桌面分支实验的投卡顺序，以及用来核验快照的八道主练题。[四种树分支方法评估与实验排班](2026-12-01-树分支方法评估与CUA-RL实验排班.md)

## 提交和验证

默认的 `ppo` 调用 verl 0.8.0 的 `RayPPOTrainer.fit()`。轻量价值头版本仍可用 `ppo --backend agentrl` 提交。两个版本和原版 GRPO 使用同一份冻结清单，12 月 1 日版共有 195 道 OSWorld 训练题，主练 67 道、组件 64 道、覆盖面 64 道。每次提交一个 AIS 作业，8 个单卡 rank 填同一行。可用 `--reviewed 文件路径` 更换通过同一套检查的题单。[统一入口](../AIS_ENTRY.txt) · [12 月 1 日题单](../configs/dataset-screen/reviewed-20261201.jsonl)

```bash
bash /home/work/aigc_video_research/wangjing/CODE/CUA-RL/AIS_ENTRY.txt ppo --smoke
```

短作业采 4 道题，每题 4 条轨迹，做一批更新并保存。正式作业去掉 `--smoke`。CPU 上的 `ppo --plan` 会打印后端、题单 SHA256 和采样预算。W&B 项目为 `wangjing07/cua-rl`。成功导出后，`bench --training-job 作业号` 可评 OSWorld、ScienceBoard、dev 和 test。[入口实现](../scripts/ais_reviewed_grpo.py) · [评测入口](../scripts/ais_bench.py)

## verl 的一批 PPO 怎样跑

1. **选题。** 默认按固定随机种子 42 打乱清单，取 16 个任务 ID，每个重复 8 次。真实指令、截图和工具描述来自 OSWorld controller 的 `start_sample`。原版 GRPO 使用 Frontier，按模型对题目的估计成功率动态调整抽样权重。要做纯算法对照，两边还需要匹配抽到的任务与顺序。
2. **采样。** 8 个 Ray 节点各持一张 GPU。verl 在采样阶段使用八个单卡 vLLM 副本，在更新阶段复用这八卡做 FSDP2。FSDP2 把模型状态拆到不同 GPU。默认每个 AIS rank 有两个桌面，同时执行最多 16 个 episode。一批 128 条请求分批占用这些桌面，每条最多 50 次 GUI 动作。每次推理最多生成 4,096 个 token，温度 0.8。初始提示最多 4,096 个 token，后续回答、截图占位和环境文本合计最多 12,288 个。达到限制时按未完成计分。
3. **把桌面反馈转为训练样本。** 每一条轨迹保留连续的截图历史。采样产生的 token 在 `response_mask` 中取 1，工具返回的文本、截图和下一轮的提示取 0。样本在最后一个动作 token 结束。正常判分保留 0 到 1 的原始分数，已识别的动作错误或步数上限记 −0.2。对于判分器缺分、已识别的基础设施错误或 vLLM 返回中止，先释放会话，再从同题初态重试一次。第二次仍无有效轨迹，就终止该批；有效的零分会进入训练。这个版本采用连续上下文，AgentRL 版本会在清除旧图后重建上下文。两个版本在长任务上可能看见不同的截图。
4. **估值与更新。** actor 是输出 GUI 动作的策略。critic 是预测后续回报的模型，从相同的 8B SFT 初始化，用每个 token 的多模态 hidden state 预测一个标量。critic 冻结视觉塔，更新语言主干及新价值头。verl 的 actor 默认同时更新视觉和语言参数，AgentRL 的原版 GRPO 冻结视觉塔。verl 用 GAE（Generalized Advantage Estimation）把终局奖励和沿途 critic 的预测变化向前累积，估计每个动作 token 相对预期好多少，γ=1，λ=0.999，跳过观察 token。actor 和 critic 各训练两遍，每批是一整个 minibatch。actor 学习率 `3e-6`、策略比率上下裁剪 0.2，沿用 verl 的 dual clip 3、reference KL 系数 `1e-4`。critic 学习率 `1e-5`、价值裁剪 0.2。旧策略概率由 verl 在更新前重新计算，另保留 vLLM 的采样概率供诊断。正式预算是 25 批、3,200 条轨迹尝试，目标为 50 次 actor 更新。多模态 critic 的显存和主机内存开销都需要在八卡实测。
5. **保存。** verl 写 actor、critic 的分片和优化器状态，并导出可独立评测的 Hugging Face actor。driver 检查最终目录和权重后才发布 `training.json` 的成功状态。正式作业每 5 批保存，分别保留最近两份 actor 和 critic。每个作业从 SFT 开始并使用独立输出目录。[本地配置](../configs/verl-osworld-ppo.yaml) · [AIS 训练 driver](../scripts/ais_verl_ppo.py) · [OSWorld Agent Loop](../scripts/verl_osworld_loop.py) · [critic](../scripts/verl_cua_value.py) · [verl 固定版本训练循环](https://github.com/verl-project/verl/blob/v0.8.0/verl/trainer/ppo/ray_trainer.py) · [verl 的 GAE 和策略损失](https://github.com/verl-project/verl/blob/v0.8.0/verl/trainer/ppo/core_algos.py)

**多模态样本有一个容易漏掉的故障。** 两条轨迹恰好等长时，verl 0.8.0 可能把四个位置坐标分量当成可变长度的维度，本地首次完整试跑就在 actor 重算动作概率时失败。共享 verl 环境已应用上游的处理方式，显式沿 token 维拼接。回归测试同时检查等长轨迹、两张真实 Calc 截图的图像占位、生成动作的 loss mask，以及判分器出错后能否正确区分缺分和合法零分。[回归测试](../scripts/test_verl_osworld.py) · [本地补丁](../patches/verl-080-mrope.patch) · [verl 上游实现](https://github.com/verl-project/verl/blob/main/verl/workers/utils/padding.py)

**这条链路验证到哪里。** Notebook 一张 A100 上使用随机初始化的 4,094 万参数 Qwen3-VL actor、2,149 万参数 critic、SFT 的真实 tokenizer 和一张历史截图，完成了一批原生 verl PPO。模拟 controller 对两条单轮轨迹分别给 0 和 1，训练器收到的平均分为 0.5。actor 和 critic 的梯度范数分别为 5.14 和 10.39。读回导出的 actor 后，第一层 attention 的 Q 投影权重最大变化约为 `6.0e-6`。同时检查了 actor 和 critic 的模型、优化器和训练状态分片。另用真实 8B SFT 做过 critic 前向和价值头更新。8B 模型在八卡上与实时 OSWorld 判分器联跑、实际可容纳的上下文、整批用时和 W&B 在线写入，还要由 AIS 短作业确认。[单卡复验脚本](../scripts/smoke_verl_ppo.py) · [运行方式](../AIS_USAGE.md)

> 两个模型都读过相同的 193 道题，只能说明候选池一致。如果它们抽到的难题比例不同、记住的截图数量不同，胜率差还包含这些因素。

## 原版到底用了什么

THUDM 用自己的 **AgentRL** 组织训练。Ray 把工作分派给各个进程。vLLM 根据截图生成下一步回答。Megatron 配合 Swift 加载视觉语言模型并计算梯度。NCCL 在 GPU 之间传新权重。仓库里确实有借鉴 verl 的张量工具和 PPO 损失代码。实际入口导入的是 `agentrl.trainer`，也直接创建 rollout、actor 和 reference 三组 worker。**actor** 是要更新的策略模型。**reference** 是冻结的起始模型，提供参照概率。作者的 wiki 也单列了需要 critic 的算法尚未接通。[官方训练循环](https://github.com/THUDM/SCALE-CUA/blob/3929e2fe364623153f2caa94ead71dc1aea50fb0/scalecua_rl/examples/training/async_trainer.py) · [AgentRL Wiki](https://github.com/THUDM/SCALE-CUA/blob/3929e2fe364623153f2caa94ead71dc1aea50fb0/scalecua_rl/trainer/docs/wiki/Home.md)

| OSWorld 配置 | 论文主实验 | 作者公开 YAML | 我们的 AIS GRPO | 我们的 AgentRL PPO |
|---|---|---|---|---|
| 每批任务 × 每题 rollout | 32 × 8 | 16 × 8，异步 | 16 × 8，异步 | 16 × 8，整批同步 |
| 桌面并发 | 600 | 配置 256 | 常用拓扑默认 16，实际看注册数 | 同 GRPO |
| GPU 分配 | 64 × H800，16 卡生成、48 卡训练/参照 | 25% 生成。总卡数运行时读取 | 8 × A100，2 卡生成、6 卡训练/参照 | 同 GRPO，价值头在 CPU |
| 张量并行 TP（把一个模型切到几张卡） | 生成 TP2、训练 TP4 | TP2、TP2 | 八个单卡 rank 时两个 TP1 生成副本，训练 TP2、数据并行 3 份 | 同 GRPO |
| 训练长度 | 至多 1,000 轮 | `max_steps=1000`，从 1 开始且严格小于上限，最多 999 次机会 | 25 次机会，每个有效批更新 actor 一次 | 25 批，每个有效批更新 actor 两次 |
| 上下文与生成 | 表 10 的序列上限 40,000。每局 50 个 turn | 每次生成至多 4,096 token。任务配置 30,000。vLLM 引擎上限 200,000 | 继承 YAML | 继承 YAML |
| 保存 | 每 25 轮 | 每 25 轮，配置保留 1 份 | 每 5 轮及最后一轮，保留上限 2 | 同 GRPO，另存 critic 和它的优化器 |

论文列是作者报告的 OSWorld 主实验设置。公开 YAML 明确针对 Qwen3-VL，它给 custom loop 传入 `max_total_len - 10`，上面的 30,000 对应 29,990 的分段长度检查。AIS 的训练并发取配置上限 32 和已注册桌面槽位数的较小值。八个 rank 各启 2 台桌面时就是 16。如果平台给一个进程八张可见卡，生成侧配置走 TP2。论文表 11 的 OSWorld 平均每轮 672.1 秒对应 64 张 H800 和 600 个环境。八卡作业的 ETA 需要用自己的桌面吞吐测量。[论文表 10–11](https://arxiv.org/html/2607.11185v1) · [AIS 基础配置](../configs/qwen3vl-osworld-original-pilot-8gpu.yaml) · [按实际资源生成配置](../scripts/ais_pilot.py)

## 从一道题到一次更新

1. **选题。** Frontier Sampling 根据每题最近成功率选择任务。起点是每题 4 次有效试做，获得满分才计成功。目标成功率 0.5，高斯权重的宽度是 0.25。每批先按权重排名，从前 `3 × 批大小` 中加权抽大部分任务，再从其余任务随机抽一部分。随机比例配置 0.2，实现有整数取整。完成后用 0.2 的权重纳入这批的成功率。反复做同一道题，是为了在相同目标下得到不同结果。[采样器](../SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/agentic/dynamic_sampler.py)
2. **做题。** 一条 **rollout** 是模型在一个独立桌面上从开题到结束的整次尝试。以“冻结表格首行及前两列，再改名”为例，选单元格、点菜单、改表名是同一次尝试中的不同 **turn**。每个 turn，vLLM 读指令和截图，温度 0.8，生成动作及各个生成 token 的旧对数概率。custom loop 把工具调用交给桌面执行，环境返回新截图。模型输入图配置为 1280×720，动作使用相对坐标。最多 50 个 turn。[任务分派](../SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/components/task_manager.py) · [生成 worker](../SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/workers/vllm/async_vllm_worker.py) · [桌面执行](../SCALE-CUA/osworld_env/worker/src/session.py)
3. **判分与切段。** 判分器读取真实桌面或文件的最终状态，可以返回部分分。合法未完成按配置给 −0.2。我们的 AIS 路径丢弃基础设施错误和无有效评分的尝试。长历史中的截图分批移除，OSWorld 的目标保留数是 5，至少累积 5 张可移除截图才清一次。当历史重建时保存训练片段，重放的旧上下文被标成 0，刚生成的回答 token 标成 1。这张 **loss mask** 决定哪些位置参与更新，截图和环境反馈提供上下文。一个 turn 可生成很多 token，一条 rollout 也可跨多个片段。[视觉分段及奖励](../SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/agentic/loops.py)
4. **更新策略。** 训练进程用相同截图和历史重新计算刚才那些回答的概率，把新概率除以采样时的旧概率，得到概率比。**advantage** 表示“这一步比基准好多少”，正值鼓励该输出，负值压低它。裁剪限制单次更新对概率比的激励幅度。另算冻结 reference 的对数概率，加入小的 KL 惩罚，控制策略偏离起点的程度。Megatron 完成反向传播和优化器更新，NCCL 把参数同步给 vLLM，后续尝试开始使用新权重。[策略损失](../SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/algorithms/loss_funcs.py) · [Megatron worker](../SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/workers/megatron/megatron_worker.py) · [权重同步](../SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/components/nccl_tensor_comm.py)

## GRPO 的训练信号

**GRPO**（Group Relative Policy Optimization）用同题其他尝试当基准。例如同题八次、四成四败，成功样本得到正 advantage，失败样本得到负 advantage。八次全得同一个分时，标准化后的组内信号为零，KL 项仍单独计算。公开代码用组内均值和样本标准差，分母加 `1e-6`。论文按完整 rollout 定义组内统计，公开 trainer 先展开视觉片段，再按 `group_id` 做统计。终局奖励复制到该局每段，所以拆出较多片段的一局在代码的均值、标准差里占更大权重。我们保留了这条 GRPO 对照路径。[论文附录 D](https://arxiv.org/html/2607.11185v1) · [分组实现](../SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/algorithms/advantage.py) · [组内标准化](../SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/algorithms/core_algos.py)

actor 学习率 `3e-6`，weight decay 为 0，BF16，冻结视觉编码器，启用梯度检查点和分布式优化器。按有效 token 归约，打包目标为每个 microbatch 8,000 token。裁剪的概率比区间是 `[0.8, 1.28]`，负 advantage 使用 dual clip 系数 3。KL 系数 `1e-4`，entropy 系数 0。采样和计算训练概率的温度都是 0.8。训练只使用指定训练划分，dev/test 另行评估。[本地完整配置](../configs/qwen3vl-osworld-original-pilot-8gpu.yaml)

**16×8 是异步 GRPO 的名义批量。** 队列最多预发两批，首步默认等待 `1.7 × 128` 个结果，按八条成组，至少需返回 224 个尝试槽位。后续达到门槛后会取走当时已完成的整组，严格判分还会丢弃含缺失结果的组。因而作业跑了 25 个 step，不能据此声称拿到 3,200 条有效轨迹。收集跨越权重更新时也可能混入较早策略的动作。[训练循环](../SCALE-CUA/scalecua_rl/examples/training/async_trainer.py) · [结果缓冲区](../SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/components/buffer.py)

## AgentRL 轻量 PPO 的训练信号和八卡取舍

**PPO**（Proximal Policy Optimization）在这里使用 actor 和一个可训练的 **critic**。critic 学的是“在这张桌面、这段回答前缀下，继续执行预计能拿多少分”。例如已经冻对行列、尚未命名的状态，可能比连单元格都没选对的状态更有希望。训练没有给这两个时刻人工打分。critic 能否学出差异，要靠实际轨迹和留出的题验证。一次点击或输入可能由许多 token 表达，所以 token 级 advantage 也不等于这个 GUI 动作的独立贡献。

| 参数 | 本次实现 |
|---|---|
| 采样 | 同一 SFT、题单、Frontier 和终局判分。每批恰好派发 16×8 个尝试，等每个成功、失败或出错的槽位返回，再更新。PPO 可独立保留同组其他有效轨迹。 |
| 价值模型 | 复用冻结的多模态 reference 前向。在每个生成 token **之前**取 64 个固定词表位置的 logits，即模型给候选 token 的原始分数。TP 各分片只汇总这 64 维。CPU 上的 LayerNorm → 64 维线性层 → Tanh → 标量预测价值，共 4,353 个可训练参数。 |
| GAE | Generalized Advantage Estimation 用相邻状态的预测差和最终奖励估计 advantage。只沿真正生成的 token 计算，同一次尝试跨片段接续，最后一个 token 加一次终局奖励，终局之后价值为 0。截图和重放历史不推进时间。折扣 γ=1，λ=0.999。跨 1,000 个生成 token 的残差权重约为 0.37。 |
| 策略更新 | 使用采样时记录的旧概率，按本批所有有效生成 token 标准化 advantage。actor 用同一批做 2 次完整更新，区间 `[0.8, 1.2]`，关闭 dual clip。actor 学习率、显式 reference KL 和 entropy 系数沿用 GRPO。两次更新间保持旧概率及 advantage 固定。数据并行需要对齐 microbatch 个数时，纯填充片段的梯度权重为零。 |
| 价值更新 | 用更新前的旧 value 生成固定目标 `old value + GAE`。Adam 学习率 `3e-4`，价值裁剪 0.2，每批有效 token 随机打乱、每 2,048 个一小批、共 2 个 epoch，梯度范数上限 1，初始化种子 42。 |
| 保存与追踪 | 同步 actor 权重，保存 actor、critic 权重、各自优化器及采样状态，完成写入后发布迭代标记。W&B 记录每个 actor epoch 的梯度和裁剪比例、critic 损失、更新前的 explained variance，以及每批可用轨迹数。 |

具体计算时，记当前前缀的估值为 Vₜ，下一生成位置的估值为 Vₜ₊₁。先算 δₜ = rₜ + γVₜ₊₁ − Vₜ，再倒序算 Aₜ = δₜ + γλAₜ₊₁。只有每局最后一个生成位置的 rₜ 有终局奖励。比如一局分成三段、最终得 0.5，PPO 计算一次 0.5 并向前传播。三段之间的截图仍会通过下一位置的 V 影响估计。

这里选择 64 个 logits 是八卡下的工程假设。它们来自看过图像的冻结模型，复用了原本为 KL 就要做的前向。生成 token 每个只需传 128 字节 BF16 特征，无需再驻留一套 8B critic 和它的优化器。代价是价值头看见的状态信息有限。如果 `critic/explained_variance_before` 长期接近零或为负，说明在有目标方差的批次上，对回报差异的预测接近或差于常数预测。值得拿更强的 hidden-state 价值头做对照。训练损失下降不足以说明 critic 帮助了策略。这个实现是 token 级 PPO，Turn-PPO 还需要定义整次 GUI 动作的价值和训练目标。[PPO 配置](../configs/qwen3vl-osworld-ppo-8gpu.yaml) · [价值头与 GAE](../scripts/cua_ppo.py) · [接入 AgentRL 的补丁](../patches/rl-token-ppo.patch)

## 公开项目怎么选

截至 2026-11-29，下面前三个仓库的默认分支在最近一周都有提交。表内链接固定到调研时核验的代码。最后一列是对我们这个 8×A100、真实 OSWorld 桌面场景的判断。

| 项目及最近核验的提交 | 已有能力 | 对我们的限制与取舍 |
|---|---|---|
| **verl**，11-28 | 同步 PPO 配置、独立 critic 和多轮 Agent Loop，适合拿来校准标准 PPO 的实现。[PPO 配置](https://github.com/verl-project/verl/blob/22a8903ae6e661adc19ea9f8af2b9397eb5773c9/verl/trainer/config/ppo_trainer.yaml) · [Agent Loop](https://github.com/verl-project/verl/blob/22a8903ae6e661adc19ea9f8af2b9397eb5773c9/docs/advance/agent_loop.rst) | 如果整套迁移，需要复验图片删减后的 token 对齐、桌面重置、判分及八卡放置。这些差异本身就可能改变成绩。 |
| **OpenRLHF**，11-27 | 有可执行的 Ray + vLLM PPO 示例和独立 critic worker。把 actor、critic 和生成所需的资源写得很明确。[作业脚本](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/examples/scripts/train_ppo_ray_hybrid_engine.sh) · [critic](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ray/ppo_critic.py) | 若采用同量级可训练 critic，就要为参数、梯度和优化器重新做显存预算。当前 6 张训练卡还放了 reference。示例不能直接给出我们的 GUI 吞吐。 |
| **AReaL**，11-28 | 显式跟踪在途样本和策略版本，限制异步采样时数据可落后多少次更新，附带测试。[实现](https://github.com/areal-project/AReaL/blob/9c83e31bdbe0f051446f41fa96dd1bdb523d25fc/areal/infra/staleness_manager.py) · [测试](https://github.com/areal-project/AReaL/blob/9c83e31bdbe0f051446f41fa96dd1bdb523d25fc/tests/test_staleness_manager.py) | 异步有望减少等慢桌面的时间，但一个 GUI episode 能跨几十次模型调用。若要借它提速，应先记录到 turn 的策略版本，再衡量吞吐和旧策略偏差。 |
| **CUA-Lite / Lite.ScaleCUA**，10-12。环境侧参照 | 直接适配 **THUDM** 的 OSWorld `rl_tasks` 及 `generated_tasks`，复用轻量桌面并列出不支持的任务。[适配器说明](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/lite/gym/envs/lite/scalecua/README.md) | 它移植的是任务环境。训练器、VM 和 ScienceBoard 仍由其他组件提供。切换桌面实现要先对同题做初态零分、已知成功轨迹满分、重复 reset 三项对照，避免通过改变判分提高表面吞吐。 |

## 怎样用 AgentRL 的实验记录判断系统瓶颈

**第一张表应比较“每 GPU 小时拿到几条可用于训练的轨迹”和“相同有效轨迹预算下的 dev 分数”。** 只看 GPU 利用率会漏掉卡在 reset、截图或判分的桌面。只看训练 step，又会把 GRPO 的异步批量和 PPO 的两次 actor 更新算成相同工作量。PPO 满跑 25 批时派发 3,200 次尝试，至多有 50 次 actor 优化器更新。报告比较时还应列出尝试数、有效数、生成 token 数、实际 actor 更新数和 GPU 小时。

- **先量桌面长尾。** 看 `ppo/episode_seconds_p50`、`p95`（可用轨迹耗时的中位数及第 95 百分位）、`timings/gen` 和 `ppo/usable_episodes_per_gpu_hour`。后者按训练 step 墙钟时间和 8 张卡计算。整个作业的成本还要加启动和收尾。若长尾明显，用同批任务比较每 rank 两台与三台桌面，即 16 与 24 台，同时记录缺分率、CPU、内存和临时盘。多开桌面也可能令 CPU 仿真的每台 VM 都变慢。
- **再看训练侧。** `timings/ref`、`timings/update_critic`、`timings/update_actor`、`timings/sync_params` 分别给出参照前向、CPU 价值更新、策略更新和权重广播耗时。若主要耗在生成与桌面，优先改善 reset、健康检查和长尾。若 reference 或 actor 占比高，再测片段长度与 microbatch。PPO 的同步边界可以消除跨版本采样，也会让更新等待最慢的桌面。
- **控制实验归因。** AgentRL PPO 和 GRPO 同题单同判分，但还同时改变了采样同步方式、裁剪和每批优化次数。默认对比回答的是“整套配置谁更好”。要判断收益是否来自 critic，需要再匹配采样预算、裁剪和优化次数。dev 用于挑设置，test 留到选定设置后报告。

**AgentRL 版本的验证范围。** 本地核过正式 PPO、短 PPO 和 GRPO 的 entry 计划，从固定上游源码重放补丁并比对实际 trainer。还用两个 Gloo 进程运行了 Megatron 的 TP2 参照前向损失，分片算出的特征和 token 对数概率与整词表直接计算一致。用模拟桌面回执驱动实际训练循环，也验证了缺失一条轨迹后仍能完成两次 actor 调用、保存并恢复到下一批。回归测试覆盖分片特征对齐、跨视觉片段的 GAE、基础设施缺失、补齐小题池和 checkpoint 恢复。在 notebook 一张 A100 上，用真实 OSWorld SFT 权重、两张 Calc 历史截图各生成 4 个 token，并以指定的 0/1 奖励更新 critic 和 actor 的末层归一化参数。两者有非零梯度，actor 参数发生变化，critic checkpoint 读回一致。八卡 Ray/Megatron 的在线 PPO、真实桌面判分和 W&B 在线记录仍待 AIS 实跑。单卡结果不能用于推断成功率或训练总时长。[单卡测试](../scripts/smoke_token_ppo.py) · [回归测试](../scripts/test_token_ppo.py)
