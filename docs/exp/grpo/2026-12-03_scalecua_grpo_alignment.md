# ScaleCUA 的 rollout logprob 与我们的 GRPO 首步验证

2026-12-03，北京时间。对照 THUDM/SCALE-CUA 的 `3929e2f` 和本项目锁定的 verl `1d3c1ae`。本轮在 verl 上对齐策略目标，沿用 128 题训练池，先验证一次完整更新。[ScaleCUA 论文附录 D](https://arxiv.org/html/2607.11185v1#A4) · [作者的策略损失实现](https://github.com/THUDM/SCALE-CUA/blob/3929e2fe364623153f2caa94ead71dc1aea50fb0/scalecua_rl/trainer/src/agentrl/trainer/algorithms/loss_funcs.py#L98-L170)

## 上一轮卡在哪里

- **23799490** 完成首批 16 题 × 8 条 rollout，进入训练时调用了 `_compute_old_log_prob`。旧策略前向开启了 entropy，词表张量再申请 21.53 GiB 时，80 GB 卡上可用 19.91 GiB。作业在第一次 actor 更新前失败，完成 0/25 次更新。这条栈把故障定位到了 rollout 后的训练阶段。[旧作业回执](../../../runs/ais-distributed-rl/job-23799490-4cbreh4f/result.json) · [该次 W&B 输出](../../../runs/ais/verl-grpo-128-main/wandb/wandb/run-20261203_050301-mple4vmw/files/output.log)
- **23801562** 是沿用旧配置的另一轮。12 月 3 日 14:34 检查时，它已进入训练流程，W&B 出现 vLLM 请求，保存的 Hydra 配置仍为 `bypass_mode: false`，尚无最终回执。它的进度应与下面的新 smoke 分开统计。[作业回执](../../../runs/ais-distributed-rl/job-23801562-eijy3vwq/training.json) · [该次 W&B 输出](../../../runs/ais/verl-grpo-128-main/wandb/wandb/run-20261203_063055-j8vpvh1r/files/output.log)

## 这次具体对齐了什么

| 项目 | 新 entry 的行为 |
| --- | --- |
| 策略比率 | vLLM 在温度 0.8 下返回实际采样 token 的 `processed_logprobs`。GRPO driver 在视觉分段和 DP 补齐后把 `rollout_log_probs` 直接交给 actor 作为 `old_log_probs`。当前 actor 仍做前向和反传，优化比率为 `exp(logπ_current − logπ_rollout)`。 |
| 策略损失 | 使用 verl 标准 clipped loss，裁剪区间为 [0.8, 1.28]，负 advantage 的 dual-clip 上限为 3。额外 IS 权重和拒绝采样均关闭。冻结 SFT reference，保留系数 1e-4 的 low-variance KL。entropy 系数为 0。 |
| 跨段 advantage | 同题每条真实 episode 只参与一次组内均值与样本标准差计算。该 episode 的全部视觉分段共享同一个 advantage。新默认对有效 assistant token 取均值；如需复跑旧的逆长度加权消融，可显式设置 `CUA_GRPO_EPISODE_WEIGHT=1`。 |
| 动作边界与补齐 | 工具回复、观察、补齐行不贡献策略梯度。driver 跳过旧策略前向，同时保留 worker 初始化时的标准 clipped loss。verl 通用 bypass 的诊断会拒绝纯补齐微批；当前路径用全局有效 token 数归一化，允许这类本地微批对梯度贡献 0。 |
| 其他超参 | 冻结 ViT，学习率 3e-6，weight decay 为 0，每批一个 actor epoch。OSWorld 每回合上限 50 轮，视觉窗口保留 5 张图，最少移除阈值为 5。 |

作者发布的 actor 默认对有效 token 取均值。发布版的 advantage 函数按输入条目分组，一个 episode 展开成多条时可能被计数多次。我们采用论文式 (3) 的口径，先按 episode 去重，再把 advantage 分给各段。verl 的标准 loss 另有对极端 log-ratio 的数值截断（±20）。[作者的 advantage 实现](../../../SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/algorithms/advantage.py) · [作者的 vLLM 配置](https://github.com/THUDM/SCALE-CUA/blob/3929e2fe364623153f2caa94ead71dc1aea50fb0/scalecua_rl/trainer/src/agentrl/trainer/workers/vllm/async_vllm_worker.py#L40) · [本项目 GRPO 配置](../../../scripts/ais_verl_ppo.py) · [采样与动作 mask](../../../scripts/verl_osworld_loop.py) · [GRPO driver](../../../scripts/verl_osworld_trainer.py) · [episode advantage](../../../scripts/episode_grpo.py)

## 当前规模与实验选择

| 项目 | 本轮正式配置 | ScaleCUA 论文 OSWorld 主实验 |
| --- | --- | --- |
| 题目与抽样 | 128 题，主练 67、广度 35、组件 26，shuffle seed 42 | Frontier Sampling，按成功率更新采样权重 |
| 每步采样与步数 | 16 题 × 8 条，25 步；smoke 单独取 4 × 4、1 步 | 32 题 × 8 条，最多 1,000 步；消融使用 16 题 |
| 资源 | 8 个单卡 rank，16 个桌面，rank 0 零桌面；FSDP2，vLLM TP=1 | 64 张 H800，600 个并发环境，Megatron TP=4，vLLM TP=2 |
| 长度 | prompt 14,336、response 12,288，vLLM 上下文上限 28,672 | 最大序列长度 40,000 |

当前选择保留固定题池和抽样方式，便于比较后续 GRPO、Turn-PPO 和 TreeGRPO。首轮 wall time 或回报不能直接外推到论文规模。[冻结题单](../../../configs/dataset-screen/reviewed-128-20261202.jsonl) · [论文附录 D，表 10–11](https://arxiv.org/html/2607.11185v1#A4)

## DAPO 在这轮实验里的取舍

当前基线已经采用 DAPO 的 Clip-Higher（下侧 0.20、上侧 0.28）和按有效动作 token 取均值。ScaleCUA 另外保留了 SFT reference KL。DAPO 在数学长回答上使用的软长度惩罚会改变桌面任务的奖励，本轮沿用 OSWorld 判分与 50 轮上限。直接采用 vLLM 的采样 logprob 是本次 ScaleCUA 对齐项，与是否启用 DAPO 的动态补采可以分别验证。[DAPO 原论文，第 2–3 节](https://arxiv.org/html/2503.14476v1) · [ScaleCUA 附录 D](https://arxiv.org/html/2607.11185v1#A4)

复查旧作业 `23799490` 时，按 session ID 把控制器终态与七个桌面 worker 的 `result.txt` 对齐，再按任务归组。128 条记录覆盖 16 题、每题 8 条，其中 84 条正常完成、44 条触及轮数上限。按训练奖励重算，**13/16 组存在组内差异**，另外三组分别全为 1、全为 0、全为 −0.2。从首个 session 建立到最后一个 session 结束约 60.7 分钟。若后续批次也保持 13/16 的有效率，凑齐 16 个有效组平均需采约 19.7 组，增加约 23% 的轨迹。这是单批估算，不能直接换算成总耗时。[旧作业控制器日志](../../../runs/ais-desktop-services/worker-sujdsv_v/controller.log) · [训练奖励映射](../../../scripts/verl_osworld_loop.py)

**实验顺序。** 先让当前 smoke 跑通 actor 更新和 checkpoint，再从正式配置的前 3 批记录零方差组占比、有效动作 token 占比、每桌面小时产出的有效组数。若多个批次持续出现信号稀疏，再对照测试 DAPO 的同策略、有预算上限的补采。在视觉分段前按同题真实 episode 的最终训练奖励判断有效组，保留部分分差异，基础设施失败单列重试。ScaleCUA 的 Frontier 用历史成功率在执行前选题；DAPO 的组过滤观察当批 rollout 后才作决定。两者分开实验才能判断各自节省的桌面时间。当前 OSWorld driver 尚未接入 verl DAPO recipe 的补采循环。[verl 官方 DAPO recipe](https://verl.readthedocs.io/en/latest/algo/dapo.html) · [现有 episode 指标](../../../scripts/episode_grpo.py)

## Entry 与验收

8 个单卡 rank 全部填同一行。smoke 会分配独立目录，在 W&B 项目 `wangjing07/cua-rl` 在线记录，从 SFT 开始，采 16 条轨迹，做一次 actor 更新并保存 HF checkpoint。

```bash
bash /home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/train_grpo_full.sh --smoke
```

正式作业使用下列 entry，每步 128 条 rollout，每 5 步保存一次。默认目录 `runs/ais/verl-grpo-scalecua-128-main` 与旧目标的目录独立。两种模式均可追加 `--plan` 预览。[启动脚本](../../../scripts/train_grpo_full.sh)

```bash
bash /home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/train_grpo_full.sh
```

**CPU 验证已通过。** smoke 和正式 entry 的 plan 读取同一份 128 题清单，SHA-256 为 `d7844ef740fd36ba0482f160f8b9a4565c5d8572e15b1c81f79408a4bfe7165c`。AIS 配置预检使用实际 SFT 路径、8×1 卡拓扑和 16 桌面，通过了 1 步 smoke 的 Hydra/verl 校验。两组 CPU 回归共 24 项，覆盖动作 logprob、跨段轨迹、正负 advantage 的裁剪、补齐行梯度和桌面分配。[verl/桌面回归](../../../scripts/test_verl_osworld.py) · [episode 与启动配置回归](../../../scripts/test_cua_rl_fixes.py)

**GPU 首步已通过。** 作业 `23802297` 于北京时间 12 月 3 日 15:34 成功结束。8 个单卡 rank、16 个桌面完成 4 题 × 4 条 rollout 和 1 次 actor 更新。回执确认使用 `rollout_log_probs` 与 `token-mean`。已核对 step 1 的 8 份模型分片、8 份优化器分片、8 份额外状态分片及 HF 索引引用的全部 8 个权重文件。[作业回执](../../../runs/ais-distributed-rl/job-23802297-xhn5q6d7/training.json) · [HF checkpoint](../../../runs/ais/verl-grpo-smoke-b9qx6h71/checkpoints/global_step_1/actor/huggingface)

| Step 1 指标 | 实测 |
| --- | --- |
| 轨迹与奖励 | 16 条中 6 条满分，episode 平均训练奖励 0.275；4 组中有 3 组存在组内差异，有效动作 token 占 71.85% |
| 策略更新 | 梯度范数 0.4344，`actor/ppo_kl` 0.000703，`actor/pg_clipfrac` 0.195% |
| 用时 | W&B 计时 17 分 21 秒，其中桌面 rollout 12 分 02 秒、reference 前向 47 秒、actor 更新 1 分 56 秒、保存 checkpoint 2 分 28 秒 |
| 显存 | actor 报告的峰值 allocated 46.77 GiB、reserved 53.98 GiB |

6/16 是本批采样时的满分数。它可以核对 reward 和训练信号，训练效果仍需用独立评测衡量。截至北京时间 15:39，共享运行目录尚无新版 25 步正式作业记录；16 题 × 8 条的单步显存和吞吐仍待实测。[W&B 运行](https://wandb.ai/wangjing07/cua-rl/runs/rbbclblj) · [指标摘要](../../../runs/ais/verl-grpo-smoke-b9qx6h71/wandb/wandb/run-20261203_071707-rbbclblj/files/wandb-summary.json)
