# 2026-12-02 · `verl` GRPO 系统与算法优化记录（128 题主线首轮）

12 月 2 日下午的实测显示，24 路时每节点 3 桌面和 4 桌面均出现截图恢复失败。配置修复后，16 路作业 `23768626` 已进入真实采样，首批因同一道 Chrome 题两次截图超时退出。下文的 66.00 和 46.12 分钟/批均为推算值。故障证据、取屏修复与验证结果见[启动与采样故障复盘](2026-12-02_grpo_smoke_failure_review.md)。

- **分支与基线**：`feat/ais-distributed-grpo`（基于 `4afb37c` 与锁定的 `third_party/verl@1d3c1ae`；不修改 `third_party/verl` 子模块）
- **目标作业**：8×A100（8 单卡 rank）、128 题主线清单 [`reviewed-128-20261202.jsonl`](../../../configs/dataset-screen/reviewed-128-20261202.jsonl)（`d7844ef740fd`：主练 67 / 组件 26 / 广覆盖 35）、25 批 × 16 题 × 8 采样 = 3,200 条轨迹
- **前置基线与问题依据**：
  - 12 月 1 日 24 路 OOM 故障：Ray Object Store（2 GiB 上限）因传输 float32 `pixel_values` 触发 30.5 GiB 落盘，叠加 Rank 0 本地 3×8 GiB VM 与 FSDP offload 导致容器主机内存被杀。
  - 12 月 1 日 Turn-PPO smoke（AIS `23726699`，16 条轨迹）：9/16 条轨迹未拿到终局评分（10–12 步长度截断计 `-0.2`），单次 checkpoint 保存 252.9s，且 `resume_mode: disable` 无法断点续训。
  - 12 月 2 日 128 题耗时分解（[桌面采样提速复核](../../../site/2026-12-01-CUA-RL桌面采样提速复核.md)）：每条均值 **430.59s** = 初始化 **64.03s (14.9%)** + 模型请求 **163.76s (38.0%)** + 桌面交互 **202.80s (47.1%)**；静态 8 分块轮转 16 路平均 **66.00 分钟/批**，理想 24 路 **46.12 分钟/批**。
  - 12 月 2 日 24 路首跑（AIS `23744985` / 补丁 `4afb37c`）：验证了 Rank 0 零桌面 + 4 GiB VM 在 24 路（`[0,4,4,4,3,3,3,3]`）下成功注册且无 OOM；但 5 次 `/screenshot` 连续读超时全部落在承载 **4 台 TCG 桌面**的 3 个节点（主要是 Chrome 题）。`4afb37c` 已合入同客体 X11 取屏恢复（[ais_guest_screenshot.py](../../../scripts/ais_guest_screenshot.py)、[ais_osworld_worker.py](../../../scripts/ais_osworld_worker.py)、[ais_verifier.py](../../../scripts/ais_verifier.py)）；此外如 24 路仍有 4-VM 节点 TCG CPU 限速，可优先试 **`CUA_RL_TOTAL_DESKTOPS=21`（`[0,3,3,3,3,3,3,3]`，全集群无 4-VM 节点）**。

---

## 一、改动清单与设计依据

### P0：正确性、可靠性与资源边界

| 编号 | 优化项 | 涉及文件 | 默认配置与回退开关 | 预期收益 / 解决的风险 |
|---|---|---|---|---|
| P0-1 | **断点自动续训 + 可选跳过中间 `hf_model` 导出** | [verl-osworld-ppo.yaml](../../../configs/verl-osworld-ppo.yaml), [ais_verl_ppo.py](../../../scripts/ais_verl_ppo.py), [ais_reviewed_grpo.py](../../../scripts/ais_reviewed_grpo.py), [verl_osworld_trainer.py](../../../scripts/verl_osworld_trainer.py) | `trainer.resume_mode: auto`；通过 `--run-dir <目录>`（或 `CUA_VERL_RUN_DIR`）复用运行目录自动续训；`CUA_SAVE_INTERMEDIATE_HF=1`（默认保留中间 HF 供中途 `bench`，设为 `0` 仅终步导出）；`CUA_MAX_CKPT_TO_KEEP` 可调 | 避免 42h 长作业在平台限时/单节点故障时前功尽弃；需要时可减半中间存盘耗时并消除 Rank 0 CPU gather 内存尖峰 |
| P0-2 | **跨视觉分段保持 vLLM Sticky Session** | [verl_osworld_loop.py](../../../scripts/verl_osworld_loop.py) | 整条 episode 复用同一个外层 `request_id`（`LLMServerClient` 内部每轮已自动生成新的 vLLM `uuid4().hex`） | 防止第 2/3/4 段被负载均衡甩到其他 vLLM 副本，保住保留的 5 张历史图 `mm_processor_cache` 与系统/任务 Prefix Cache |
| P0-3 | **GRPO 强分组校验 + Episode 等权 + 诊断指标** | [episode_grpo.py](../../../scripts/episode_grpo.py), [verl_osworld_trainer.py](../../../scripts/verl_osworld_trainer.py) | 缺失/空 `uid` 或跨组/跨 `cua_tree_uid` 冲突直接 `raise ValueError`；默认 `CUA_GRPO_EPISODE_WEIGHT=1`（按 `mean_ep_tokens / ep_tokens` 对齐 episode 权重；设为 `0` 回退原版 `token-mean`） | 消除缺 `uid` 静默合并 bug（为 Tree-GRPO 铺路）；消除 50 步失败轨迹相对 10 步成功轨迹 4–5× 的梯度主导；W&B 新增 `cua/grpo_effective_token_frac`、`pos/neg_token_frac`、`pos/neg_ep_tokens_mean` |
| P0-4 | **显式 vLLM 多图上限与多模态缓存上限** | [verl-osworld-ppo.yaml](../../../configs/verl-osworld-ppo.yaml) | `rollout.limit_images: 12`、`engine_kwargs.vllm.mm_processor_cache_gb: 2` | 防止不同 vLLM 版本默认多图上限偏低导致报错，同时把 8 副本主机图像缓存封顶在 ~16 GB |

### P1：吞吐提速与细粒度观测

| 编号 | 优化项 | 涉及文件 | 默认配置与回退开关 | 预期收益 |
|---|---|---|---|---|
| P1-5 | **释放 GRPO（无 Critic）的 vLLM 推理性能** | [verl-osworld-ppo.yaml](../../../configs/verl-osworld-ppo.yaml), [ais_verl_ppo.py](../../../scripts/ais_verl_ppo.py), [smoke_verl_ppo.py](../../../scripts/smoke_verl_ppo.py) | `enforce_eager: false` + `compilation_config: {cudagraph_mode: FULL_AND_PIECEWISE, cudagraph_capture_sizes: [1,2,4,8]}`；`max_num_batched_tokens: 8192`、`max_num_seqs: 8`；GRPO `gpu_memory_utilization: 0.72`（Turn-PPO `0.55`）。回退开关：`CUA_VLLM_ENFORCE_EAGER=1`、`CUA_VLLM_GPU_MEM_UTIL=...` | 启用 CUDAGraphs 压低 29 轮 decode 延迟；KV/Prefix Cache 容量翻倍（~20 GB → ~42 GB）；单条 5 图切段 prompt 不再被 4096 强拆 2 次 prefill |
| P1-6 | **采样端零 `pixel_values` 解析算 `image_grid_thw` + 训练端 `use_dynamic_bsz`** | [verl_osworld_trainer.py](../../../scripts/verl_osworld_trainer.py), [verl-osworld-ppo.yaml](../../../configs/verl-osworld-ppo.yaml), [ais_verl_ppo.py](../../../scripts/ais_verl_ppo.py) | `fast_image_grid_thw` 通过 `smart_resize` 解析计算并与 `input_ids` 中 `<\|image_pad\|>` 数量交叉校验（不一致自动回退 `super()`）；`actor/critic.use_dynamic_bsz: true`，`ppo_max_token_len_per_gpu: 26624`，`log_prob_max_token_len_per_gpu: 32768`。回退：`CUA_DYNAMIC_BSZ=0` | 采样后处理省掉整批 ~80 GB 废弃 float32 分配与 event-loop 阻塞；训练端自动把短段与 2-token padding 行打包，加速 `old_log_prob` / `ref_log_prob` / `update_actor` |
| P1-7 | **全局动态抢占任务池 + 细粒度采样阶段计时** | [verl_osworld_trainer.py](../../../scripts/verl_osworld_trainer.py), [verl_osworld_loop.py](../../../scripts/verl_osworld_loop.py), [ais_verl_ppo.py](../../../scripts/ais_verl_ppo.py) | `agent.yaml` 写入 `global_dispatch: true, global_slots: slots`；`OSWorldAgentLoopManager` 按题间条带序入队并动态分派至最少在飞 worker；`reward_extra_info` 增记 `osworld_slot_wait_seconds`、`osworld_mm_seconds`、`osworld_decode_tokens`；`timing` 增记 `agent_loop/dispatch_wall_seconds` | 彻底消除单个 worker 遇重试或慢题时其余 14+ 台桌面空转的尾延迟，天然适配 `[0,3,3,2,2,2,2,2]`（16 路）与 `[0,4,4,4,3,3,3,3]`（24 路） |

### P2：前序已合入底座与结构约束（`017e4bb` + 本次）

- `third_party/verl` 继续保持仅 6 行最小补丁（`1d3c1ae`），全部业务适配收敛在 `CUA-RL/scripts/` 与 `configs/`。
- Rank 0 默认零桌面（`CUA_RL_RANK0_DESKTOPS=0`）+ 4 GiB VM + 懒加载 `_cua_image_bytes` + Visual Context Segmentation（5/5）+ 冻结 Actor ViT，作为 GRPO / Turn-PPO / Tree-GRPO 的统一底座。

---

## 二、标准启动命令

```bash
# 1) 项目根目录使用 AIS 的训练解释器和锁定的 verl，确保配置测试实际执行
PYTHONPATH="$PWD/third_party/verl:$PWD/../../ENV/cua-verl-080-overlay:$PWD/scripts" \
  ../../ENV/cua-rl-ais-cu129/bin/ais-python -m unittest \
  test_cua_rl_fixes test_verl_turn_ppo test_verl_osworld test_ais_reviewed_grpo test_pilot_protocol -v

# 2) 单步 smoke（4 题 × 4 次，验证 CUDAGraph wake/sleep、dynamic_bsz、fast_image_grid_thw、全局池与 HF 导出）
bash AIS_ENTRY.txt grpo --backend verl --reviewed configs/dataset-screen/reviewed-128-20261202.jsonl --smoke

# 3) 正式 25 批 GRPO（固定 --run-dir，中断后原命令重提交即可自动续训；默认 16 路 Rank 0 零桌面）
bash AIS_ENTRY.txt grpo --backend verl \
  --reviewed configs/dataset-screen/reviewed-128-20261202.jsonl \
  --run-dir /home/work/aigc_video_research/wangjing/CODE/CUA-RL/runs/ais/verl-grpo-128-main

# 4) 如前 3 批稳定，21 路（全节点 ≤3 VM，避开 4-VM TCG 限速崖）或 24 路提速对照
env CUA_RL_TOTAL_DESKTOPS=21 bash AIS_ENTRY.txt grpo --backend verl \
  --reviewed configs/dataset-screen/reviewed-128-20261202.jsonl \
  --run-dir /home/work/aigc_video_research/wangjing/CODE/CUA-RL/runs/ais/verl-grpo-128-21d

env CUA_RL_TOTAL_DESKTOPS=24 bash AIS_ENTRY.txt grpo --backend verl \
  --reviewed configs/dataset-screen/reviewed-128-20261202.jsonl \
  --run-dir /home/work/aigc_video_research/wangjing/CODE/CUA-RL/runs/ais/verl-grpo-128-24d
```

---

## 三、验收红线与观测指标

1. **Smoke（step 1）必查项**：
   - vLLM `enforce_eager=false` + `sleep(level=2)` / `wake_up` 切换无 CUDA OOM 或 hang（若异常，立即用 `CUA_VLLM_ENFORCE_EAGER=1` 定位）。
   - `osworld_truncated_by_length` 接近 `0`，终局有效评分覆盖率显著高于旧 smoke 的 `43.75%`。
   - Ray Object Store 落盘为 `0 GiB`（或可忽略），Rank 0 主机内存留有充足余量。
   - `cua/grpo_zero_var_group_frac`、`cua/grpo_effective_token_frac`、`cua/episode_full_credit_rate` 正常入账 W&B。
2. **正式前 3 批 & 16 vs 24 路判据**：
   - 记录 `timing_s/gen`、`timing_s/old_log_prob`、`timing_s/ref`、`timing_s/update_actor`、`timing_s/save_checkpoint` 与 `agent_loop/dispatch_wall_seconds`。
   - 24 路若前 3 批整批采样墙钟较 16 路缩短 **≥ 15%**（即争用倍率 ≤ 1.21）且缺分/重试率无系统性上升，则切换 24 路完训；否则保持 16 路。

---

## 四、实验后反馈记录（跑完后回填，用于复利）

### 4.1 作业与运行元信息

| 阶段 | AIS 作业号 | W&B Run | 桌面配置 | Commit SHA | 备注（是否触发过回退开关 / 续训） |
|---|---|---|---|---|---|
| Smoke (`4×4`) | _待填_ | _待填_ | 16 路 (`[0,3,3,2,2,2,2,2]`) | _待填_ | _待填_ |
| 正式 GRPO (16 路) | _待填_ | _待填_ | 16 路 (`[0,3,3,2,2,2,2,2]`) | _待填_ | _待填_ |
| 24 路对照（可选） | _待填_ | _待填_ | 24 路 (`[0,4,4,4,3,3,3,3]`) | _待填_ | _待填_ |

### 4.2 系统性能实测对比（vs 改造前基线）

| 指标 | 改造前基线（`23726699` / 离线回放） | Smoke 实测 | 正式 16 路（前 3 批均值） | 正式 24 路（如测） | 结论 |
|---|---|---|---|---|---|
| `timing_s/gen` / `dispatch_wall_seconds` | 66.0 min/批（16 路理论） | _待填_ | _待填_ | _待填_ | _待填_ |
| `timing_s/old_log_prob` + `ref` | 29.0s（16 条 smoke） | _待填_ | _待填_ | _待填_ | _待填_ |
| `timing_s/update_actor` | 65.9s（16 条 2 epoch） | _待填_ | _待填_ | _待填_ | _待填_ |
| `timing_s/save_checkpoint` | 252.9s（actor+critic） | _待填_ | _待填_ | _待填_ | _待填_ |
| Rank 0 峰值主机内存 / Ray 落盘 | 24 路 OOM / 30.5 GiB 落盘 | _待填_ | _待填_ | _待填_ | _待填_ |
| 终局有效评分覆盖率 / 长度截断率 | 43.75% / 56.25% | _待填_ | _待填_ | _待填_ | _待填_ |

### 4.3 算法与学习动态观察

| 指标 | Step 1 | Step 5 | Step 10 | Step 15 | Step 20 | Step 25 |
|---|---|---|---|---|---|---|
| `cua/episode_full_credit_rate` | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ |
| `cua/episode_reward/mean` | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ |
| `cua/grpo_zero_var_group_frac` | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ |
| `cua/grpo_effective_token_frac` | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ |
| `cua/grpo_pos_ep_tokens_mean` / `neg` | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ |
| 冻结 dev 181 题 pass@1 | _SFT 基线_ | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ |

### 4.4 复盘与沉淀（反哺 Turn-PPO & Tree-GRPO）
- **哪些优化收益超预期？** _待填_
- **哪些假设需要修正（例如 CUDAGraph sleep/wake、24 路争用、episode 等权 vs `token-mean`、零方差题组比例）？** _待填_
- **下一轮（Turn-PPO / Tree-GRPO）直接沿用或调整的参数：** _待填_
