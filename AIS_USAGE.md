# CUA-RL 在 AIS Notebook 上的桌面测试与八卡训练作业准备

八卡 PPO 使用同一份已复核训练题。[PPO Entry、配置与单卡验证](site/2026-11-29-SCALE-CUA的GRPO与八卡PPO.md)

提交 AIS 作业时，复制统一入口顶部对应的一行命令。SFT 和 Frontier 各用八个单卡 rank。Frontier 成功后，RL 只需一个作业，训练和桌面服务均在这一个作业内启动。[AIS_ENTRY.txt](AIS_ENTRY.txt)

- `sft` 接续冻结的 SFT 评测作业 23495234。
- `frontier` 从 23493157 继承 250 次已核验的试次，rank 6 补跑六次。rank 0 等齐八个分片，核验全部 256 次后发布 RL 使用的成功率文件。加 `--plan` 可预览各分片。
- 在 8 个各有一张 A100 的 AIS rank 上，全部使用同一个 `rl` Entry。rank 0 启动一个 GRPO driver，两个单卡 vLLM 副本提供 rollout，其余六张卡承载 Megatron actor/reference，actor 张量并行度为 2。
- 分布式作业默认每个 rank 启动一个两路 OSWorld worker，八个 rank 共有 16 路。八个 worker 注册完成后开始训练，初始成功率来自 `runs/ais-frontier-campaigns/repair-23493157-rates.json`。已有专用 controller 时可设置 `CUA_CONTROLLER_URL`。
- 单实例八卡也可使用同一条 `rl` Entry，本地 rollout 使用两卡张量并行，本机 OSWorld worker 提供 32 路容量。
- 分布式 `rl` 会先验证 NCCL、八个 GPU UUID 及 Ray 的 2+6 卡放置。`rl --check-only` 可单独运行此检查。日志打印本次 `runs/ais-distributed-rl/job-*` 目录，`placement.json` 记录放置，`trainer.json` 指向训练配置和指标，`result.json` 记录作业终态。

## verl PPO

八卡共用一条 Entry。首次验证用 `bash AIS_ENTRY.txt ppo --smoke`，正式 25 批用 `bash AIS_ENTRY.txt ppo`。原有轻量 critic 可用 `ppo --backend agentrl`。三者的预算都能先用 `--plan` 查看。PPO 和 Turn-PPO 的 driver 与 Ray worker 都从 `third_party/verl` 加载框架，使用 AIS 环境中的 PyTorch 和 vLLM。主仓库锁定了含多模态位置编码修正的 fork 提交。新环境在项目根目录初始化子模块，再将额外 Python 依赖装入所有 AIS 节点可读的共享目录。

```bash
git submodule update --init -- third_party/verl
PIP_CONFIG_FILE=/dev/null ../../ENV/cua-rl-ais-cu129/bin/ais-python -m pip install \
  --no-deps --target ../../ENV/cua-verl-080-overlay -r configs/verl-ppo-080-requirements.txt
```

修改框架时，在子模块内切到开发分支 `cua-rl-v0.8.0`，提交并推送到 fork，然后回主仓库用 `git add third_party/verl` 提交并推送新的子模块指针。其他训练节点检出主仓库后运行上面的 `git submodule update` 即可复现对应版本。[verl 开发分支](https://github.com/AVAW-sudo/verl/tree/cua-rl-v0.8.0)

8 个单卡 rank 共用一个 Ray 集群，rank 0 的 driver 使用原生 verl 训练循环。默认 16 个并发桌面。配置、W&B 工作目录、checkpoint 和最终报告在 `runs/ais/verl-ppo-*` 下。[采样、判分、参数与验证](site/2026-11-29-SCALE-CUA的GRPO与八卡PPO.md)

Notebook 上也能用一张空闲 GPU 验证 verl 的更新与保存。下面的程序从真实 SFT 读取 tokenizer，构造小型随机模型，并用一张历史截图和预设的 0/1 回报模拟桌面。它会打印临时输出目录。

```bash
PYTHONPATH="$PWD/third_party/verl:$(realpath ../../ENV/cua-verl-080-overlay):$PWD/scripts" \
  OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  ../../ENV/cua-rl-ais-cu129/bin/ais-python scripts/runtime_env.py scripts/smoke_verl_ppo.py
```

### Turn-PPO

八个单卡 AIS 实例共用同一条 Entry，每个实例启动两个桌面。用 `bash AIS_ENTRY.txt turn-ppo --plan` 可查看正式题单的 SHA-256 和预算。

```bash
bash /home/work/aigc_video_research/wangjing/CODE/CUA-RL/AIS_ENTRY.txt turn-ppo
```

每批 16 题，每题采 8 条轨迹，训练 25 批，每 5 批存盘。每个 GUI 回复开始前估计一次状态价值，按轮计算 GAE，用整段回复的新旧对数概率之差求和后计算 PPO 比率。critic 拟合每轮的折扣回报，actor 保留普通 PPO 的参考策略 KL 正则。训练 driver 在线记录到 `wangjing07/cua-rl`，run 名与 `runs/ais/verl-turn-ppo-*` 输出目录同名。[Turn-PPO 论文表 1 与公式 2](https://aclanthology.org/2026.findings-eacl.328.pdf#page=4)

## RL 实验记录与 checkpoint 评测

正式 `ppo`、`grpo` 和 `rl` 作业由训练 driver 创建一个 W&B run，每个训练 step 上报训练器已有的指标，包括 reward、梯度范数、吞吐量和耗时。run 名和本次训练输出目录同名。driver 从项目根目录的 `WANDB_API_KEY.txt` 读取凭据，Git 已忽略该文件。AgentRL 的逐步指标也保存在本次训练目录的 `metrics/` 下。verl 写入作业日志和 W&B。[W&B 项目](https://wandb.ai/wangjing07/cua-rl)

训练完成后，新建一个八个单卡 rank 的 AIS 评测作业，在下面的 Entry 里把 `训练作业号` 换成分布式 RL 作业的数字 `JOB_ID`。入口从这次训练的 `training.json` 读取最终 checkpoint。评特定训练步时，可把 `--training-job 训练作业号` 换成 `--checkpoint /完整路径/global_step_25/huggingface`。评训练前的起点时用 `--checkpoint osworld-sft`。

```bash
bash /home/work/aigc_video_research/wangjing/CODE/CUA-RL/AIS_ENTRY.txt bench --training-job 训练作业号
```

默认让同一份权重分别跑 OSWorld 的 361 题、ScienceBoard 的 169 题，以及研究划分的 dev 181 题和 test 177 题。两个官方基准使用各自的 released 配置。要和之前的 ScienceBoard 双配置 SFT 评测对照，可以加 `--scienceboard-setup both`，另行报告恢复初始环境后的 169 个分数。dev 和 test 使用对应 RL 任务的判分器，每题一次 rollout。选 checkpoint 时可加 `--benchmark dev`，也可用 `--benchmark heldout` 仅评 dev 和 test。用 `bench --plan` 可在 CPU 查看题量和分工。

每组独立汇总在 `runs/ais-benchmarks/评测作业号/summary.json`。先看 `scored/expected` 了解实际判分的题数。全部题都有分数时报告 `mean_score`。有缺分时，`mean_on_scored` 只覆盖取得有效分数的任务。

## 八卡训练环境验证

查看某个资源规格或镜像的实际配置时，使用 `scripts/ais_entry.sh train-settings`。作业日志会输出 `AIS settings`，每个执行 Entry 的 rank 也会在 `runs/ais-training-settings/check-*/settings.json` 保存自己的配置。报告含 GPU 型号、驱动、设备可见性、rank 分配，以及 Entry 解释器和共享 `test-gpu` 解释器各自的包版本、实际驱动库和 GPU 求和结果。退出码 0 表示配置采集完成；每个解释器的 GPU 结果见对应 `attempts` 中的 `passed`。正式八卡验收使用下面的 `train-check`。

用候选训练镜像挂载本项目共享盘。单实例八卡和八个 AIS rank 均可使用下方 Entry，各 rank 原样执行同一行。共享环境 `cua-rl-ais-cu129` 为 A100、驱动 550.90.07 构建，包含 Python 3.12、PyTorch 2.10.0+cu129、vLLM 0.19.0 和 CUDA 12.9 编译器。其 `bin/ais-python` 设置训练库和工具链搜索路径。核心版本见[CUDA 12.9 版本清单](configs/ais-agentrl-cu129-core.txt)，完整包版本见环境内的 `installed-packages.txt`。

```bash
CUA_TRAIN_PYTHON=/home/work/aigc_video_research/wangjing/ENV/cua-rl-ais-cu129/bin/ais-python /home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh train-check --all-ranks
```

共享盘环境已在 Notebook 的单张 A100 MIG 上通过 Transformer Engine 和 FlashAttention 的 BF16 前向、反向。Ray 子进程使用同一环境执行了 vLLM RMSNorm，并对一个线性层完成了一次非零权重更新。AIS 作业 23499874 的集合通信回执记录了分布在五台主机上的八个 rank 和八个独立 GPU UUID，各 rank 的训练环境检查通过，NCCL 求和为 36。正式 GRPO 启动时会在该次分配上单独验证 Ray 放置。[八卡 AIS 回执](runs/ais-training-runtime/check-rrwjkb3r/runtime.json) · [单卡环境报告](runs/ais-training-runtime/check-hwixw742/runtime.json) · [Ray 子进程报告](runs/ais-training-runtime/check-hwixw742/single-gpu-worker.json)

Entry 先用训练解释器执行一次 GPU 求和。遇到 CUDA 错误 803 时，它会用宿主驱动库路径再试一次，求和成功后才采用该路径。每个 rank 的 `runtime.json` 在 `cuda_driver_probe.attempts` 中记录实际加载的驱动库、PyTorch 版本和求和结果，`selected` 是最终采用的记录下标。

单实例模式核对八卡 NCCL 求和、每卡 BF16 前后向、AgentRL 修复版本和训练包版本锁，再用本地 Ray 为 rollout 预留两卡、为 actor/reference 预留六卡。通过后报告写入 `pilot_layout_compatible: true`。

八 rank 模式沿用 AIS 分配的设备和 rendezvous 地址。各 rank 检查训练解释器并交换结果，报告在 `distributed_nccl.participants` 列出主机、GPU UUID、解释器和依赖错误。即使训练包不齐，已有可用 PyTorch/CUDA 的 rank 仍参与 NCCL 求和。全组通过时 `passed` 为 `true`。八 rank 的 `check` 报告将 Ray 放置标记为 `not_run`，该项由 `rl` 或 `rl --check-only` 实测。两种模式都在日志中打印 `runs/ais-training-runtime/check-*/runtime.json` 的实际位置。

SFT 的分数核对、ScienceBoard 初始化差异、OSWorld 评分器验证和 AIS 小样本 entry 见[重测前审计](SFT_EVALUATION_AUDIT.md)。

## 单卡 SFT 吞吐对照

在一个 A100 80 GB Pod 上用下列 Entry 比较同一组完整 ScienceBoard 轨迹。四组按顺序运行，共用一个 vLLM 服务。每道题都有独立的 VM 写入层、输出目录、50 步上限和上游评分器。

```bash
/home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh sft-perf --tasks Celestia/Celestia_A-04 ChimeraX/ChimeraX_A-03 --variants cold:1 cold:2 snapshot:2 snapshot-gui:2
```

| 配置 | 桌面如何运行 |
|---|---|
| `cold:1` | 逐题冷启动，作为对照 |
| `cold:2` | 两个独立题目子进程并行，各自冷启动 |
| `snapshot:2` | 第一次开机生成干净快照，各题用私有副本启动，核对还原标记和客体时钟后再设置任务 |
| `snapshot-gui:2` | 同上。标准鼠标键盘指令复用该客体私有的 PyAutoGUI 进程，其他指令走上游控制器 |

日志首行给出 `runs/ais-sft-performance/<实验编号>`。每组的 `released/timing.json` 记录墙钟耗时、有效评分数和动作数。模板创建耗时另记，首批总耗时应加上这次构建。带 GUI 加速的对照还会在保存快照后的测试桌面上回放相同鼠标和键盘操作，检查输入文字和光标终态。完整轨迹仍使用原采样配置，各组动作数可能不同。

新建全量作业时可通过 `CUA_SFT_DESKTOPS` 设置每张卡的独立桌面数，通过 `CUA_SFT_BOOT_MODE` 选择上述启动方式。默认值为 `1` 和 `cold`。作业协议记录这两项设置，已有作业续跑使用它自己的冻结版本。

### 2026-11-24 Notebook 实测

单个 A100 80 GB MIG 实例（7g.80gb），12 vCPU、96 GiB 内存、QEMU TCG，每台 VM 配 4 vCPU 和 8 GiB。两道 ScienceBoard 发布配置的正式题共用已加载且校验过的 SFT 权重，各组保留 50 步上限、动作后的等待、截图和原评分器。计时从启动首个评测器到收到最后一个结果。镜像准备、vLLM 启动和一次性模板构建单列。[逐题分数、时序和完整来源](runs/ais-sft-performance/scienceboard-x7vs6ea3/comparison.json)

| 单卡配置 | 两题墙钟 | 总动作 | 有评分 | 有评分题/小时 | 得分（Celestia / ChimeraX） |
|---|---:|---:|---:|---:|---|
| 冷启动，串行 | 23 分 31 秒 | 53 | 2/2 | 5.10 | 0.5 / 0 |
| 冷启动，2 桌面 | 18 分 41 秒 | 53 | 2/2 | 6.42 | 0 / 0 |
| 快照，2 桌面 | 10 分 54 秒 | 29 | 2/2 | 11.02 | 0.5 / 0 |
| 快照和常驻输入，2 桌面 | 9 分 34 秒 | 53 | 2/2 | 12.55 | 0 / 0 |

最快一组与串行都走了 53 步，墙钟缩短 59.3%。模板首次构建 131 秒，节点本地实际占用 1.78 GiB。首批包含模板构建约 11 分 45 秒。双桌面的 VM 启动到可用从 159–163 秒降到 8.8–9.1 秒，两个还原检查均通过。固定的七个键鼠指令从 14.67 秒降到 2.82 秒，两端均得到文字 `abc13` 和光标坐标 `(180, 140)`。Celestia 完整桌面步骤（动作、等待、取图）中位数从 11.36 秒降至 4.39 秒。原模型开启采样，各次推理时长、轨迹和任务得分会变化。这两题验证了执行和评分链路。全题集的吞吐与分数需要单独统计。

同一台 Notebook 用 OSWorld 的 SFT 权重测了 1 道 Chrome 和 3 道 GIMP，两组均启用快照及常驻输入。四桌面同时还原时，从启动 VM 到可用的单机时间由 20–21 秒升至 47–67 秒。四桌面的动作吞吐更高，其中一道 GIMP 走满 50 步，双桌面时该题 4 步结束。两种并发的轨迹与耗时需一起看。[四题逐项结果](runs/ais-sft-performance/osworld-0if6ls2w/report.json)

OSWorld 四题复测命令如下。

```bash
/home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh sft-perf --benchmark osworld --tasks chrome/06fe7178-4491-4589-810f-2e2bc9502122 gimp/d52d6308-ec58-42b7-a2c9-de80e4837b2b gimp/7b7617bd-57cc-468e-9c91-40c4ec2bcb3d gimp/b148e375-fe0b-4bec-90e7-38632b0d73c2 --variants snapshot-gui:2 snapshot-gui:4
```

| 每卡桌面 | 四题墙钟 | 有评分 / 满分题 | 总动作 | 动作/小时 | 有评分题/小时 |
|---|---:|---:|---:|---:|---:|
| 2 | 8 分 08 秒 | 4/4 有评分，4 题满分 | 25 | 185 | 29.54 |
| 4 | 12 分 11 秒 | 4/4 有评分，3 题满分 | 79 | 389 | 19.71 |

OSWorld 第一次冷启动等待 600 秒仍未返回桌面。重新启动后，模板构建用了 143 秒。模板入口现会保留超时证据，并在任务开始前用一块新的写入盘重试一次。每个已开始评分的题目仍使用自己的轨迹。[首次冷启动记录](runs/ais-sft-performance/osworld-lzchkpv2/service-omr1_6jo/template.log)

下一轮新建全量作业建议用 **8 个 Pod，每个 Pod 一张 A100、两个独立桌面**，全作业最多同时执行 16 题。Notebook 测试覆盖两个基准的发布配置。完整八卡运行和 ScienceBoard 的恢复初始化使用相同入口，其耗时需按实际作业记录。使用新作业编号可单独统计新配置。

```bash
CUA_SFT_DESKTOPS=2 CUA_SFT_BOOT_MODE=snapshot-gui /home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh sft-audit --full
```

## 8 个单卡 Pod 的 SFT 全量重测

### 从 23487614 接续剩余 114 次评测

11 月 24 日 19:42（北京时间），rank 0 已结算自己的 91 题，随后在汇总阶段读取 rank 1 的 `status.json` 时收到 `EACCES` 并退出。新的全量启动器直接访问共享作业目录，遇到分片状态文件暂时不可读时会打印路径并重试，累计最多等待 120 秒。旧作业按原冻结协议续跑时也使用该协调逻辑。

在 AIS 新建 **8 个单卡 Pod** 的作业，使用下方 Entry。已校验的 585 个评分会被继承，剩余队列为 OSWorld 12 次、ScienceBoard 发布初始化 27 次、恢复初始化 75 次。Notebook 上在命令末尾加 `--plan` 可复核清单。

```bash
CUA_SFT_DESKTOPS=2 CUA_SFT_BOOT_MODE=snapshot-gui /home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh sft-audit --full --reuse-scored-from 23487614
```

### 从 23464108 切到双桌面，并继承已评分题

在 AIS 中等旧作业结束，或停下旧作业并等所有 Pod 退出，再用 **8 个单卡 Pod** 提交这一行。旧作业运行期间，在 Notebook 执行相同命令并在末尾加 `--plan` 即可只读查看各组可继承数、缺分数、剩余数和已评分均分。切换时入口会重新盘点，此后新作业的八个分片共用一份固定清单。

```bash
CUA_SFT_DESKTOPS=2 CUA_SFT_BOOT_MODE=snapshot-gui /home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh sft-audit --full --reuse-scored-from 23464108
```

入口按基准、权重版本、初始化配置和题目 ID 对齐，每条有效评分还会核对镜像、评测源码和终态记录。有效的 0 分、部分分和满分都会跳过。基础设施失败、评分器待复核、中断和未开始的题进入新作业的队列。已完成终态记录但尚未来得及写 rank 回执的有效评分也可接回。

新作业的 `full/reuse/manifest.json` 保存继承时点、旧作业协议、逐题来源和原始证据路径。最终 `full/summary.json` 在每组列出继承与新评分的数量，分母仍分别为 361、169、169。混合汇总适用于接续评测，独立比较新旧配置时可按每题的 `reused_from` 字段分组。若新作业此后还需重启，沿用相同的双桌面环境变量，加 `--full --resume-job <新作业号>` 继续其冻结版本。

**继续作业 23464108。** 该作业的 rank 1 在完成 9 题后读到了旧版评测器，第 10 题在参数解析时退出。共享目录中的三个脚本已按原 episode 的 SHA-256 恢复。全量入口现在为每个评测作业单独保存评测脚本、补丁和推理配置，新分配的 Pod 也读取同一份副本。原作业结束后，用 8 个单卡 Pod 和下面的 Entry 继续，进度仍写入 `23464108/full`。

```bash
/home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh sft-audit --full --resume-job 23464108
```

恢复前核对了 51 条已结算记录，其中 49 条有有效评分。另有 7 题在模型调用后中断，保留轨迹供复核。续跑会执行剩余 641 次评测，包含 rank 1 参数解析失败的 Chrome 题。用同一命令追加 `--plan` 可以校验原作业协议及八个分片。

沿用 Frontier 已验收的镜像和共享盘，创建 **8 个实例，每实例 1 张 A100 80GB** 的 AIS 作业。所有实例使用同一行 Entry。

```bash
/home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh sft-audit --full
```

Rank 0–3 用 OSWorld SFT 各跑 91、90、90、90 题，共 361 道无 Google Drive 的官方题。Rank 4–7 用 ScienceBoard SFT 各领 43、42、42、42 题，每题在独立桌面分别运行发布初始化和恢复初始化。三组一共 699 次评测，每个 Pod 同时运行一个桌面。按旧集群每题末次尝试时长和此次分片回算，OSWorld 最慢分片约 11.3 小时，ScienceBoard 两轮约 14.2 小时。AIS 节点冷启动、在线任务和恢复初始化会改变总时长；如需设置作业时限，建议留 36 小时。

每题的日志、轨迹及评分保存在 `runs/ais-sft-evaluations/<JOB_ID>/full/rank-<RANK>/<released或restored>/tasks/<domain>/<id>/`。对应配置下的 `summary.json` 逐题更新。同一作业的 rank 重启后读取已有结果，跳过已评分和已有启动证据的中断题。单题默认限时 90 分钟，已开始的题超时或报错后保留证据、继续下一题。推理服务退出或评测器未能启动时，rank 会报告失败。最后看 `full/summary.json` 的三组 `scored/expected` 和 `mean_score`；每组收齐有效评分才给全表均分。

## 8 个单卡 Pod 的 SFT 小样本重测

在 AIS 创建 **8 个实例、每实例 1 张 A100 80GB** 的作业。把下面一行粘贴到 Entry，平台在每个 rank 执行相同命令。沿用已验收的 Frontier 作业镜像与共享盘挂载。入口会自行准备独立的推理和评测环境。

```bash
/home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh sft-audit
```

Rank 0–3 各跑两道 OSWorld 题。Rank 4–7 各跑两道 ScienceBoard 题，先跑发布初始化，再在新桌面上跑恢复初始化，两次共用该 Pod 的 ScienceBoard SFT 服务。总计 16 道不同的题、24 次评测。每个 Pod 同时运行一个桌面。[固定题单](configs/benchmarks/sft-audit-8.json)

日志中的 `AIS SFT audit rank` 给出当前分片和输出路径。各 Pod 将结果写到 `runs/ais-sft-evaluations/<JOB_ID>/audit-8/rank-<RANK>/`。各分片结束后，`audit-8/summary.json` 按 OSWorld、ScienceBoard 发布和 ScienceBoard 恢复三组显示覆盖率与分数。每组收齐 8 个有效评分后才计算该组均分，初始化或评分异常的题保留明细。


AIS 八卡通信已在独立 Entry 作业 **23455214** 验收。八个 rank 分别在一张 A100-SXM4-80GB 整卡上参与 NCCL，八个 GPU UUID 各不相同，跨三台主机求和得到 36。交互 Notebook 用于准备数据和服务。当前 GRPO 入口按单进程本地八卡启动 Ray，需要匹配的资源分配或分布式适配。共享根目录为 `/home/work/aigc_video_research/wangjing`。[作业 rank 0 原始报告及全部参与者](runs/ais-gpu-checks/20261123T092712Z-qt_9s1c4/report.json)

2026-11-23 的 Notebook 可见 1 个 A100-SXM4-80GB MIG 7g.80gb 设备，驱动为 550.90.07，CPU 配额为 12 核，内存上限为 96 GiB，容器内没有 `/dev/kvm`。共享环境的 CUDA 张量运算成功。QEMU 6.2 的 TCG 模式已通过真实 OSWorld 和 ScienceBoard 桌面测试。

## 2026-11-24 修复后续跑 Frontier

八个单卡 Pod 可直接续跑作业 23458687 的 Frontier 初始化。AIS 给新作业分配数字 JOB_ID，每个 rank 读取自己的旧分片，在新目录中复制已验收的记录，只执行剩余轮次。入口字段粘贴下面一整行。

```bash
/home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh frontier --reuse-from 23458687
```

| 旧作业的 256 个槽位 | 数量 | 处理 |
| --- | ---: | --- |
| 分数与 worker 评分日志、session、终态和固定模型协议匹配 | 187 | 沿用原始分数、attempt 和轨迹。其中 7 条的目标文件读取返回 404，按原判分器对文件缺失的规则保留。 |
| 评分服务异常 | 12 | 在新作业重新执行。11 次触发 Bash 记录钩子异常，1 次遇到 accessibility 接口 HTTP 500。 |
| 尚无终态 | 57 | 重新执行。其中 7 次旧尝试已有模型调用，补跑将产生新轨迹。 |

合计补跑 69 次。每个 rank 的 `reuse.json` 记录来源、文件哈希、对应评分日志行以及补跑原因。这里只使用同一 AIS 作业的记录。每题四轮齐全后在 Notebook 执行 `scripts/ais_entry.sh frontier --merge 新作业数字ID`，校验全部 256 项，生成 `verified/initial_pass_rates.json`。[逐槽清单](runs/ais-reproduction/rl-repair-U9vnXOoj/frontier-reuse.json)

每个 RL 桌面在任务初始化前验证 Bash 正常退出和非零退出。旧镜像只在该次虚拟机的可写层移除两个失效的记录钩子。用原始电源设置判分验证了 0、0.5 和 1 三档分数。评分阶段的客体 HTTP 5xx 或传输失败会使该轮进入错误处理。训练端排除该轨迹及其不完整的 GRPO 组，保留队列计数。TCG 模式先准备已验收的干净快照，再为每一轮独立恢复和校时。用真实 controller 连续启动两轮同题，收到首次观察分别用了 45.7 秒和 44.4 秒；第一轮人为满足一项条件得 0.5，第二轮恢复后直接结束得 0。这是单题的两次启动耗时。[评分对照](runs/ais-reproduction/rl-repair-U9vnXOoj/verifier-controls.json) · [worker 实测](runs/ais-reproduction/rl-repair-U9vnXOoj/worker-control.json)

正式 GRPO 保留 rollout TP=2、actor TP=2 和每组 8 次采样。当前入口要求同一进程可见八卡。旧训练 Python 的解释器指向旧集群，Notebook 的 test-gpu 缺少 Ray、AgentRL、vLLM、Megatron、Transformer Engine 和 Swift。还需配置训练环境、能服务该作业的桌面 controller、完整的 Frontier 初始成功率和持久 checkpoint 目录。本次预检共享盘剩 25.19 GiB，单个 checkpoint 的模型分片与 HF 导出至少需要 32.66 GiB。按配置保留两份，仅权重就占 65.32 GiB，另需优化器和随机状态的空间。可以用 `CUA_CHECKPOINT_DIR` 指定另一个已挂载的持久目录。预检会拦截空间低于权重下界的作业。[训练入口实测](runs/ais-reproduction/rl-repair-U9vnXOoj/train-preflight.log)

在 Notebook 的一张 A100 上实际运行 `frontier --probe`。冻结的 OSWorld SFT 模型完成 18 次模型调用，worker 对真实任务返回 `completed` 和满分 1。初始化占 31.9 秒，推理占 59.7 秒，环境交互占 120.0 秒。该独立试跑单独留档，补跑清单仍是 69 次。[模型试跑](runs/ais-frontier-probes/trial-p24p1ubn/episodes/probe.json)

更换训练镜像后，可在 AIS 用下面的入口单独检查训练运行时。该入口使用 Entry 的 Python，也可以通过 `CUA_TRAIN_PYTHON` 指定训练解释器。每个 Pod 在 `runs/ais-training-runtime/` 写独立报告。它会实际导入 Ray、vLLM、AgentRL、Megatron、Swift，运行 Transformer Engine 与 FlashAttention 的 BF16 前向和反向测试，并比对核心包版本锁。Notebook 的 test-gpu 在依赖检查阶段退出。[本机运行记录](runs/ais-training-runtime/check-g5tn9z1k/runtime.json)

```bash
/home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh train-check
```

Checkpoint 的每个模型分片只由一个副本写入。六个本地 Gloo 进程实测两个分片各写一次，两个文件均可重载。AIS 启动器在宣布训练完成前检查最终步的标记、TP 分片、HF 索引及分片、优化器和随机状态文件。八卡保存和恢复仍待真实训练环境验收。[六进程保存测试](runs/ais-reproduction/rl-repair-U9vnXOoj/checkpoint-writers.json) · [训练补丁](patches/rl-integrity.patch)

## 2026-11-24 AIS 上的 GRPO 复现排查

截至北京时间 17:27，8 张 A100 已在作业 23455214 中跨 3 台主机完成 NCCL 求和，结果为 36。AIS 的 64 题 GRPO pilot 尚无经过核实的非零参数更新、可重载 checkpoint 或更新后评测。本次在 Notebook 用当前 Entry 复现了预检退出，在独立 OSWorld 虚拟机验证了评分故障。旧集群单步 smoke 曾记录梯度范数 1.7614，使用的是单独的 smoke 配置。[排查快照](runs/ais-reproduction/rl-readiness-20261124-OOWwcoKy/readiness.json) · [旧 smoke](reports/smoke-online-rl-signal.json)

| 环节 | 本次看到的证据和影响 |
|---|---|
| 八卡布局 | 现在的八个单卡 Pod 各有自己的设备可见范围。`ais_entry.sh train` 使用一个本地 Ray trainer，当前配置还要求一个 rollout 资源包在同一 Ray 节点取得两张 GPU（TP=2），其余六卡用于 actor/reference。Notebook 设置 `WORLD_SIZE=8` 实测在训练前返回 2。保留现有 launcher 可选单进程可见八卡的规格。沿用单卡 Pod 时需要统一 Ray 集群及可在该布局运行的 rollout 实现。单独修改设备数量检查仍无法放置双卡资源包。[实际预检](runs/ais-reproduction/rl-readiness-20261124-OOWwcoKy/train-preflight.log) |
| 训练 Python 和桌面服务 | 当前 Entry 使用的 `test-gpu` 可运行 Torch，预检报告缺少 Ray、AgentRL、vLLM、Megatron、Transformer Engine 和 Swift。迁移的训练解释器软链接仍指向旧挂载。Notebook 上默认训练 controller 的 18520 端口连接被拒。Frontier 使用各 Pod 私有的 controller。训练需在作业内提供 trainer 可达、注册了 64 题的服务，并按有效会话数验收桌面并发。 |
| Frontier | 23458687 有 199/256 条带终态证据的记录，尚缺 57 条。rank 6 的失败尝试有 41 次 HTTP 400，对应 controller 记录的无可用 worker，另有 7 次 HTTP 500。旧集群的 242 条与这批重叠 188 个题次，两边都有的记录包含独立采样。当前没有发布通过校验的 64 题初始成功率。23464167 的 rank 0 在解析 `--primary-service` 时退出。已恢复该参数和单题探针参数，使用本机 HTTP 测试服务走通一次探针及每题四次的正式采集路径。[逐分片核对](runs/ais-reproduction/rl-readiness-20261124-OOWwcoKy/frontier-rewards.json) · [回归测试](runs/ais-reproduction/rl-readiness-20261124-OOWwcoKy/regression-tests.log) |
| 评分故障 | 已将 199 条终态按 rank、session、原始分数对回 worker 的评分快照。4 个任务的 **11 条**轨迹在评分期间出现 `_append_event` 未定义，随后均被记录为 0。干净的同版镜像在 `/run_bash_script` 执行固定成功与失败对照均返回 HTTP 500。用原 OS 电源设置题作控制实验，同一桌面上原 getter 收到空值、得 0，直接读取两项系统设置并交给相同评分规则得 0.5。该实验检验了数值奖励。Frontier 单轮成功另按满分 1 判定。静态核对至少 6/64 道 pilot 题、227 道全池题直接引用调用该接口的评分函数，逐轨迹是否触发还取决于执行路径。11 条历史记录的正确终态分数尚待复评。[11 条证据](runs/ais-reproduction/rl-readiness-20261124-OOWwcoKy/frontier-rewards.json) · [客体回包](runs/ais-reproduction/rl-readiness-20261124-OOWwcoKy/guest-verifier.json) · [原题控制实验](runs/ais-reproduction/rl-readiness-20261124-OOWwcoKy/reward-control.json) · [受影响函数](runs/ais-reproduction/rl-readiness-20261124-OOWwcoKy/bash-getters.json) |
| 训练信号 | 上游 custom loop 会把非 completed 终态的 reward 设为 -0.2。如果基础设施错误以这类终态返回且留下有效训练样本，会被当作惩罚。评分器把错误吞成数值 0 的路径也会影响优势计算。首次更新应保留每组的终态与原始奖励，并检查组内奖励差异、有效组数和非零有限梯度。[上游 custom loop](SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/agentic/loops.py) |
| Checkpoint | 检查时共享盘约余 31.6 GiB。以现有 8B 权重体积估算，训练模型与 HF 导出两份约需 32.66 GiB，另需优化器及其他状态，配置保留两份 checkpoint。原 trainer 发起 Ray 保存后即发布迭代标记。已修复本地适配器，全部 actor 返回成功后才写标记。单测注入保存失败，在正常更新和空 batch 两个分支都验证了不会误报已保存。Swift 模型分片的路径按 TP 命名，同一 TP 的多个 DP rank 在源码中写向同一路径。真正的多 rank 保存、重载和继续训练仍需验证。[保存边界](scripts/trainer_save_boundary.py) · [Swift 写盘实现](SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/checkpoint/megatron_swift_checkpoint_manager.py) |

**复现范围。** 当前 pilot 是 OSWorld 的 64 道训练题，25 次更新机会，OSWorld 留出集 30 题与该 pilot 的种子 ID 无交集。全训练清单 2,049 个变体对应 359 个原始种子，均出现在本地 OSWorld 361 题清单中。比较时应注明种子复用和训练规模。ScienceBoard 的 GrassGIS 与 Lean 异常会影响后续跨域测评。当前 OSWorld pilot 的在线奖励由另一套桌面 worker 与生成的评分函数提供。公开仓库还缺原训练 agent 模块，本项目沿用已记录的公开代理适配方案。[固定题单](configs/original-pilot/manifest.json) · [训练协议](configs/original-rl-pilot-pipeline.json)

**正式运行顺序。** 优先修复客体评分接口，回放上述原题正反例并复核可继承的轨迹。补齐 Frontier 后，再在满足 Ray 放置约束、训练环境可导入、有足够持久空间的作业里，验收一次非零参数更新、完整保存、重新加载并继续一步。通过后再投入 25 次更新机会。

## 八卡验收与 RL 复现进度（2026-11-23）

首个交付是仓库已冻结的 **64 题 OSWorld original-GRPO pilot**。先验收一次真实更新及 checkpoint，再完成既定的 25 次更新机会。完整 2,049 题训练是此后的独立实验。上游引用的 agent 模块未随公开源码提供，本次采用仓库已记录的公开 ScaleCUA agent 适配器，固定其动作与评分协议。[固定任务和评测划分](configs/original-pilot/manifest.json) · [训练超参](configs/qwen3vl-osworld-original-pilot-8gpu.yaml)

| 环节 | 已核实的进度 | 进入下一步的条件 |
| --- | --- | --- |
| GPU 分配 | 作业 `23455214` 的 rank 0 至 7 运行在 8 个 Pod，GPU 均为 A100-SXM4-80GB。三台宿主机分别承载 1、2、5 个 rank。8 份报告全部通过、退出码均为 0，各 rank 的 NCCL 求和均为 36。 | GPU 通信已通过。下一步按 rollout TP=2 的要求配置计算资源。[八个 rank 逐项验收](runs/ais-reproduction/gpu-job-23455214.json) |
| 模型与桌面 | OSWorld SFT 的 4 个分片和 OSWorld 基础镜像已在共享盘按源端 SHA-256 校验。Notebook 的真实桌面、输入、快照已通过。独立作业通过双空盘 QEMU 检查。 | 两次冻结 SFT 桌面联调均得到官方评分 1.0，完整记录为 17 轮，截图模式为 13 轮。正式 vLLM 已处理真实截图；下次作业验证目标 Pod 镜像及冷启动。[资产状态](../../RESULT/cua-rl-migration-20261123T0727Z/transfer-status.json) |
| 训练环境 | 旧训练环境锁为 CUDA 13，迁移的训练 Python 仍引用旧集群绝对路径。独立 Frontier 推理环境已在 Notebook A100 上加载模型并通过真实截图请求。 | 继续验证训练侧 Ray、AgentRL、Megatron、Transformer Engine 和 Swift，以及 rollout 和 actor 间的权重同步。[依赖锁](configs/requirements-agentrl.lock.txt) |
| Frontier 初始化 | 核对了 64×4 个题目和轮次。242 个结果与各自的 `result.json`、attempt 终态、模型 revision 和选题哈希一致。53 题已有完整四轮。缺 14 个，分布在 11 题，其中 9 个在模型调用前失败，5 个已有模型调用但没有 verifier 分数。 | 先修复 setup/RPC 并复验。保留旧记录和服务协议；终态可证明时恢复原分数。9 个零调用缺项可另记修复尝试；5 个已调用缺项不得静默重采或计零。若无法按同一协议补齐，则在新目录用 AIS 固定协议完成整组 256 次。仅用完整结果生成初始成功率。[逐项审计](runs/ais-reproduction/frontier-audit-20261123T091855Z.json) · [收集器及协议匹配规则](scripts/collect_frontier_rates.py) |
| GRPO 与评测 | AIS 上尚无有效梯度更新或新 checkpoint。旧集群的对照报告标记为 provisional。 | 按下方顺序完成 pilot，分别报告有效更新和实际评测覆盖率。[旧对照报告](reports/original-grpo-pilot-comparison.json) |

### 作业 23455214 的八卡通信结果与复跑入口

本次作业中 rank 0 在主机 `10-67-48-158`，rank 1–2 在 `10-67-48-82`，rank 3–7 在 `10-67-48-5`。八个进程分别使用进程内的 `cuda:0`，实际设备 UUID 各不相同。保留相同拓扑时可直接使用该验收结果。若以后调整作业规格，可让每个 rank 执行下列同一行来确认新分配。入口在 Conda 激活前采样，然后调用共享的 `run_env.sh`。[原始报告及 rank 映射](runs/ais-gpu-checks/20261123T092712Z-qt_9s1c4/report.json) · [探测脚本](scripts/ais_gpu_check.py)

```bash
CONDA_ENV_NAME=/home/work/aigc_video_research/wangjing/ENV/conda_envs/test-gpu /home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh gpu-check --all-ranks
```

每次调用独立写入 `runs/ais-gpu-checks/<时间>-<唯一编号>/report.json`。八个 rank 各在分给自己的设备上计算，把 1 至 8 用 NCCL 求和，再交换 rank、主机、Pod 和 PyTorch GPU UUID。验收条件为报告的 `distributed_nccl.status=passed`、`sum=36`，且 `participants` 有八个不同的整卡 A100 UUID。若只有 rank 0 启动，它会在 rendezvous 超时后留下失败报告，可据此核对 AIS 各 worker 的 Entry 和日志。若分配为一个进程独占八卡，同一条命令会走本地八卡 NCCL，以 `single_instance_8_a100=true` 和八个 36 验收。

先前作业 `23454977` 使用基础版 `gpu-check`。rank 0 收到 `WORLD_SIZE=8`，激活前后 `nvidia-smi` 均枚举同样 3 个 UUID，`NVIDIA_VISIBLE_DEVICES=4,6,7`、`CUDA_VISIBLE_DEVICES=0`，PyTorch 在一张卡上运算成功。更早的 09:10 VM 作业曾从另一个实例枚举 4 张。两者记录的都是各自实例的视图。[rank 0 基础诊断](runs/ais-gpu-checks/20261123T092030Z-ofdpika4/report.json) · [09:10 VM 报告](runs/ais-vm-checks/20261123T091046Z-f0b04088/report.json)

旧版训练入口要求单进程可见八卡。2026-11-25 更新的 `rl` Entry 同时支持上述八个单卡 Pod，启动方式和每张卡的用途见本文顶部。

### AIS 上的一条真实 SFT 轨迹

固定选用 pilot 中的 OSWorld 深色模式任务。它有公开任务初始化和评分规则，无需在线下载素材。入口在同一作业内启动专用的 AgentRL controller 和 OSWorld worker，请求首张截图，在 GPU 上用冻结 SFT 生成动作，再将动作交还上游 worker 执行和判分。运行报告位于 `runs/ais-sft-episodes/<运行编号>/report.json`，终态为 `scored` 时读取 `reward`、各轮耗时和 `terminal_status`。这是 Transformers 贪心解码的系统联调；正式 Frontier 使用其冻结的 vLLM 采样协议和单独的结果目录。[SFT 客户端](scripts/ais_sft_episode.py) · [桌面服务](scripts/ais_desktop_service.py)

```bash
/home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh sft-episode --with-worker
```

在 Notebook 上，专属 controller 注册了全部 64 道 pilot 题。下表为同一任务、冻结模型、贪心解码和评分器各运行一次的结果。两次都使用全新 OSWorld 写入层，评分器在 guest 内读到了 `prefer-dark`。[计时与两次轨迹](runs/ais-reproduction/sft-episode-comparison-20261123.json)

| 调试记录模式 | 决策轮数 | 环境交互中位数 | 整条轨迹耗时 | 官方得分 |
| --- | ---: | ---: | ---: | ---: |
| 完整记录，带无障碍树 | 17 | 37.35 秒 | 18 分 37 秒 | 1.0 |
| 默认截图模式 | 13 | 8.31 秒 | 7 分 37 秒 | 1.0 |

默认模式沿用 Frontier 的 `with_record=false`，客户端保存了 13 张经解码验证的输入截图及对应动作。每轮环境交互中位数下降 77.8%，整条轨迹用时减少 59.1%。两次决策轮数和桌面启动耗时也有差异；这组测量的范围是一道任务。复测完整记录可加 `--full-worker-trace`。[完整记录轨迹](runs/ais-sft-episodes/20261123T094936Z-c68ozrfb/report.json) · [默认模式轨迹](runs/ais-sft-episodes/20261123T100825Z-wek0xfc_/report.json)

旧集群已有动作但缺分数的 5 个 session 中，3 个在截图解码时出现 `PIL.UnidentifiedImageError`。AIS worker 在读取截图时校验 PNG/JPEG 能否完整解码，遇到坏帧沿用上游的有界重读；桌面动作只执行一次。各 VM 的 guest 服务使用独立映射的回环端口，允许 Notebook 自身占用 8080。[旧 session 审计](runs/ais-reproduction/frontier-session-errors-20261123.json) · [AIS worker](scripts/ais_osworld_worker.py)

一次联调只需要一张能容纳 SFT 的 GPU。模型端 Python 需要支持 Qwen3-VL 的 Transformers、Torch CUDA 和 Pillow。worker 使用独立的 CPython 3.10 环境，按需从共享盘取回已校验的 CPU 依赖包，解包到节点本地盘。相同内容在同一节点复用；同节点并发启动通过文件锁协调。基础镜像只读，每次分配新 qcow2 写入层，任务关闭后回收。模型加载与服务就绪检查并行，报告分别记录模型加载、桌面初始化、推理和环境耗时。可用 `CUA_VM_IMAGE`、`CUA_QEMU_PREFIX`、`CUA_MODEL_DIR` 指向已校验的本地副本，`CUA_MODEL_PYTHON` 指定策略端解释器。已发布的 worker 归档为 759 MB（十进制）。首次复制、校验、解包耗时 240.6 秒，同一 Notebook 再次定位运行时耗时 0.043 秒，另计 worker 进程启动时间。[缓存测量](runs/ais-reproduction/worker-cache-20261123.json)

### 用 8 个单卡 Pod 准备 Frontier

历史 SFT 推理服务使用 vLLM 0.11.0、Torch 2.8.0 和 TP=1，Frontier 阶段可以把独立任务分给八个单卡 Pod。已为全部 64 题生成八份 `rank-N.json`，每份 8 题，每题完整执行 4 次。分片只用已完成尝试的耗时估算成本，保留全部题目并校验哈希；它不读取 reward 数值。按历史环境估算，最慢分片由轮转分配的 4.07 小时降至 2.95 小时。AIS 实际吞吐需以正式采集计时。各 rank 在独立目录保存逐轮结果，`collect_frontier_rates.py --primary-service` 可指定本次采集的 vLLM 状态文件，避免读取旧集群服务路径。完整覆盖及协议校验后才合并为 64 题成功率。[八份分片与成本估计](runs/ais-reproduction/frontier-8pod-plan/manifest.json) · [分片生成器](scripts/ais_frontier_shards.py)

**正式推理后端。** 从旧集群恢复了 CPython 3.10、Torch 2.8.0+cu128、Transformers 4.57.3 和 vLLM 0.11.0。Notebook 用 A100 MIG 7g.80gb 实测了原来的 BF16、TP=1、200,000 token 上下文、`max_num_seqs=8` 和显存占比 0.75。服务启动用时 79.3 秒，权重使用 16.64 GiB，KV 缓存容量为 272,416 token。真实桌面截图请求返回 HTTP 200，输入 2,060 token、生成 218 token。200k 为服务配置值，此次请求长度见实测数据。[原始 HTTP 测试结果](runs/ais-frontier-services/sft-rdbxwmgu/service.json) · [服务日志与显存](runs/ais-frontier-services/sft-rdbxwmgu/server.log)

推理依赖已发布到共享盘 `ENV/cache/ais-frontier-vllm/manifest.json`。归档为 5.00 GiB，按 SHA-256 分成 21 片，每个 Pod 从共享盘并行取回，校验整包后解压到本地临时盘复用。可用 `CUA_POLICY_PYTHON` 指定 CPython 3.10、`CUA_POLICY_SITE` 指定已恢复的依赖目录。两次 Notebook 测量使用了已准备好的本地 SFT 权重与 VM 镜像；新作业默认从共享盘读取这两项。Notebook 实测推理包首次取回、校验和解包耗时 8 分 37 秒，同节点再次定位耗时 1.00 秒。重新解包的原生 vLLM 扩展已在 A100 上通过 CUDA 运算。作业备用的共享 CPython 3.10.20 同样已验证可导入原生扩展并在 GPU 上运算。worker 依赖与推理包可以并行准备。AIS 排队、八个 Pod 同时取包、共享权重与 VM 的首次读盘均需另计。[冷、热缓存实测](runs/ais-reproduction/frontier-cache-20261123.json) · [作业备用 Python 验证](runs/ais-reproduction/frontier-vllm-shared-python-20261123.json) · [共享推理包清单](../../ENV/cache/ais-frontier-vllm/manifest.json)

64 题的初始化配置中，有 43 题包含下载步骤，合计引用 73 次、涉及 69 个不同的公开文件。已按冻结数据版本校验迁入的 60 个文件，并从同一版本补齐 9 个，共 96.17 MB。worker 用只读种子缓存初始化每个 session 的私有工作目录；可通过 `CUA_TASK_CACHE` 指向其他已验证的目录。在 LibreOffice Calc 的真实 VM 中，禁用外部素材下载后，初始化耗时 171.9 秒。从 guest 内回读的 6,155 字节 XLSX 与冻结素材 SHA-256 一致。浏览器在线操作与评分器的外部依赖仍按各题实际运行记录。[真实 VM 素材验收](runs/ais-reproduction/frontier-fixture-setup-20261123.json) · [逐个素材的来源、大小和 SHA-256](runs/ais-reproduction/frontier-task-assets-20261123.json)

**AIS Entry。** 先在单卡作业上用下行验证作业镜像、持久盘、私有 QEMU 和 vLLM。入口启动一个独立 controller、一个并发为 1 的桌面 worker 和一个 vLLM 服务，使用采集器原来的 temperature=0.8、top_p=1、4096 个生成 token 和最多 50 轮。报告保存在 `runs/ais-frontier-probes/<编号>/`。已在 Notebook 走完此入口，正式采集器调用 vLLM 14 次。官方 worker 在真实 VM 读取到 `prefer-dark`，终态为 `completed`，得分 1.0；随后服务和虚拟机退出。此独立探测单列保存，正式 256 项覆盖仍按采集批次核算。[正式采集器终态](runs/ais-frontier-probes/trial-i1saf8z6/episodes/probe.json) · [其逐轮记录](runs/ais-frontier-probes/trial-i1saf8z6/episodes/os_13584542-872b-42d8-b299-866967b5c3ef_traj_verify_2/1/attempt-01.json)

```bash
/home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh frontier --probe
```

8 个单卡 Pod 各自使用相同的下一行，平台提供 `JOB_ID`、`RANK` 和 `WORLD_SIZE=8`。每个 rank 私用一套服务，在 `runs/ais-frontier-campaigns/<JOB_ID>/rank-<RANK>/` 保存自己的 8 题 × 4 轮。每个试次结束后释放该 VM，分片结束后关闭 GPU 服务和 worker。单 rank 占一张 80GB 卡，一次运行一台桌面；最大耗时还受到作业 CPU 配额、KVM 和共享盘冷读取速度影响。[作业启动与回收](scripts/ais_frontier.py)

```bash
/home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh frontier
```

作业 **23458687** 已在 AIS 正式运行该八 Pod Entry。北京时间 2026-11-23 19:40，8 个 rank 全部进入 `collecting` 并通过视觉内核冷编译，8 个推理服务的健康检查均返回 200。当时已有 4 个 rank 返回了共 11 次模型响应，评分覆盖为 0/256。后续进度查看该作业的各分片目录。[八个 rank 的启动验收记录](runs/ais-reproduction/frontier-job-23458687-startup.json)

**桌面并发预算。** 作业 23455214 的 8 份报告均显示每 Pod 有 12 个 CPU 核的配额及 84 GiB 内存。按每台 OSWorld guest 4 vCPU、8 GiB 计算，当前单 Pod 的 collector 和 worker 并发均为 1，全量 Entry 共 8 条独立轨迹。下一个测试档位是每 Pod 两台，共 16 条；单 Pod 为 guest 配置 8 vCPU、16 GiB。Notebook 已验证两台真实桌面并行启动及分别复位，目标 Pod 的双轨迹与 vLLM 共用资源的吞吐仍需实测。32 条意味着每 Pod 给 guest 配置 16 vCPU，超过已测 12 核配额。增并发前后应比较每小时取得有效终态的轨迹数及初始化超时率。GRPO 配置中的并发 32 需要训练控制器可调度相应数量的桌面；其生成侧使用 TP=2，两张 rollout GPU 需要额外验收推理吞吐。[八个 Pod 的资源报告](runs/ais-reproduction/gpu-job-23455214.json) · [双桌面测试](runs/ais-vm-checks/20261123T080658Z-a9c2323a/report.json)

八份 `status.json` 均为 `shard_complete` 后，用 `scripts/ais_entry.sh frontier --merge 作业数字ID` 在 Notebook 校验选题哈希、采样协议、推理参数、服务身份和每个终态的 attempt。全部 256 项通过后输出 `runs/ais-frontier-campaigns/<JOB_ID>/verified/initial_pass_rates.json`，可将此绝对路径通过 `CUA_FRONTIER_RATES` 提供给训练作业。[合并校验](scripts/ais_frontier_shards.py)

### GRPO pilot 用时与优化优先级（2026-11-23）

固定配置有 25 次更新机会。常规步的门槛为 16 个任务组 × 每组 8 条轨迹，合计 128 条。首步默认等待 1.7 倍，缓冲区只交付完整的 8 条一组，因此首步至少 224 条。25 步合计至少取出 3,296 条轨迹；异步预取、同时就绪的整组和末尾较慢的任务都会影响用时，空批次可能跳过优化器更新。[训练循环](SCALE-CUA/scalecua_rl/examples/training/async_trainer.py) · [按组取数](SCALE-CUA/scalecua_rl/trainer/src/agentrl/trainer/components/buffer.py) · [冻结配置](configs/qwen3vl-osworld-original-pilot-8gpu.yaml)

用历史 64 题各自的中位耗时等权估算，每条为 328.7 秒。AIS 正式采集器在同一深色模式任务上实测 408.1 秒，历史四轮中位数为 221.5 秒。按这一个任务的比例换算，预算采用每条 605.7 秒。表中前两列计时假设桌面满载、轨迹可均匀分配；整段预留按有效吞吐达到该理想值的 70%–85% 推算。这一比例是排期假设，当前缺少 AIS 完整训练步的实测。GPU 推理争用、动态选题、长轨迹和 checkpoint 落盘均可能让运行超出该范围。[64 题历史分片成本](runs/ais-reproduction/frontier-8pod-plan/manifest.json) · [AIS 单题分阶段计时](runs/ais-frontier-probes/trial-i1saf8z6/episodes/os_13584542-872b-42d8-b299-866967b5c3ef_traj_verify_2/1/attempt-01.json)

| 同时服务训练的桌面数 | 首步收齐轨迹 | 常规步收齐轨迹 | 25 次机会的训练排期 |
| ---: | ---: | ---: | ---: |
| 8 | 4 小时 43 分 | 2 小时 42 分 | 82–99 小时 |
| 16 | 2 小时 21 分 | 1 小时 21 分 | 41–50 小时 |
| 32 | 1 小时 11 分 | 40 分 | 20–25 小时 |

表内从训练具备可用数据、兼容的 Ray/TP=2 拓扑和已就绪的服务开始计时。Frontier 初始化、排队、训练环境适配、后续评测另计。当前每个 Frontier Pod 独立持有一套服务，GRPO 要让训练控制器可调度同一批桌面，并由两张 rollout GPU 共同处理生成请求。32 是训练器的并发设置，实际运行情况取决于可用桌面和共享推理服务的吞吐。前 3 个训练步应记录各步轨迹数、每小时完成数、`timings/gen`、`timings/ref`、`timings/update_actor`、`timings/sync_params` 和 `actor/grad_norm`，第 5 步再计入首个 checkpoint 的耗时和空间。

AIS 正式单题中，桌面初始化 172.5 秒，动作与评分交互 186.3 秒，模型调用 49.3 秒；其中最后一次交互 100.7 秒。可先在 8 个桌面上验收快照复用，确认任务文件、进程、时钟和初始评分均能复位，再测 16、32 桌面的每小时完结轨迹数。AIS 的双桌面 OSWorld 测试中，基础快照复位分别用了 16.0、19.1 秒，任务特有的初始化仍需执行。按每台 guest 4 vCPU、8 GiB 计算，32 台共配置 128 个 vCPU 和 256 GiB guest RAM，另需为 QEMU 和训练进程留余量。[两台桌面复位实测](runs/ais-vm-checks/20261123T080658Z-a9c2323a/report.json) · [桌面执行与评分记录](runs/ais-desktop-services/worker-he9amry3/worker.log)

**已修复轨迹重复归档。** 上游 writer 在正常关闭时先执行归档回调，又调用一次相同的回收回调。AIS worker 现在在归档和两个索引完成后解除回收回调。用正式轨迹的 16 个文件在同一 Notebook 共享盘回放，写入次数从 2 次降到 1 次，关闭耗时从 80.3 秒降到 42.7 秒。逐文件 SHA-256、任务与会话索引、失败重试、并发关闭及自动回收均已验证。这是一次归档回放，整条训练链路的提升需由新 worker 实测。[回放记录](runs/ais-reproduction/grpo-trace-archive-replay-20261123.json) · [AIS worker 适配](scripts/ais_osworld_worker.py)

**八 Pod 作业 23457507。** rank 0 的桌面 worker 完成注册，vLLM 子进程首次调用 CUDA 返回 803；10:51 UTC 八个分片均未出现终态结果。成功的八卡通信入口曾优先使用挂载的 NVIDIA 驱动并移除镜像的 CUDA compat 路径，本次 Frontier 入口此前直接继承了镜像环境。已将相同的驱动搜索顺序应用于 Frontier 策略进程，并在完整模型加载前检查一次 GPU 运算，同时在 `policy/service.json` 记录实际映射的 `libcuda.so`。Notebook 使用旧作业的环境路径复测，通过实际 GPU 运算与截图推理。修订版在目标作业的验证条件为新分片报告中出现 `cuda_preflight.total=32640`、`status=collecting` 和首个带终态的 `result.json`。[原 rank 0 日志](runs/ais-frontier-campaigns/23457507/rank-0/policy/server.log) · [修订版 Notebook 验证](runs/ais-frontier-services/sft-4ckxl9hf/service.json)

**单卡作业的 Triton 编译检查。** 作业 `trial-fz5sjs99` 在整卡 A100 上通过 CUDA 运算，加载了驱动 `550.90.07` 和 4 个权重分片。首次编译视觉旋转位置编码内核时，Triton 3.4.0 从 PTX 汇编器读到版本 13.2，超出该版编译器的映射范围。该次作业在初始化阶段退出，未产生轨迹。[作业环境](runs/ais-frontier-probes/trial-fz5sjs99/policy/service.json) · [首次编译错误](runs/ais-frontier-probes/trial-fz5sjs99/policy/server.log)

入口现在从策略解释器实际加载的 Triton 包中选择随包的 `ptxas`，先在独立的空缓存中编译并执行视觉旋转内核，逐元素校验结果，再把验证过的汇编器路径传给 vLLM 及其子进程。单卡 Entry 仍为 `scripts/ais_entry.sh frontier --probe`。在 `policy/service.json` 中查看 `cuda_preflight.ptxas_version`（冻结版本为 12.8）和 `vision_rotary_cold_compile=passed`；整条单卡试次以顶层 `status.json` 的 `scored` 为准。[预检代码](scripts/ais_frontier_preflight.py)

Notebook 用报告 13.2 的测试汇编器复现了旧报错；新版在独立冷缓存下选中包内 12.8，完成 15 次模型调用，官方得分 1.0。随后，真实 AIS 单卡作业记录镜像传入的路径为 `/usr/local/cuda/bin/ptxas`，新版实际加载了已校验运行时中的 `triton/backends/nvidia/bin/ptxas`（12.8），在整卡 A100 完成视觉内核冷编译并返回真实截图推理结果。[Notebook 官方终态](runs/ais-frontier-probes/trial-uzco8w6h/episodes/probe.json) · [目标 Pod 的实际汇编器及驱动](runs/ais-frontier-probes/trial-dhgq64_c/policy/service.json)

### 从可用 GPU 到可比较的结果

1. 并行准备 GPU 运行时和桌面服务。GPU 侧按实测驱动构建可加载 vLLM、Megatron 和 AgentRL 的独立训练环境，验收 2 卡 rollout 分配。Notebook 已完成单桌面系统联调；切到目标作业后先复测单桌面，再按 CPU、内存和实测吞吐增加并发。09:10 VM 作业实例为 8 核、64 GiB，09:20 GPU 作业的 rank 0 为 12 核、84 GiB，旧配置的 48 台桌面合计需要 384 GiB guest RAM。单实例八卡只解决模型计算，桌面可放到作业可达的独立 CPU worker。
2. 按表中审计结果完成 Frontier。核对模型 revision、64 个索引和每题 4 个有效终态，再生成 `configs/original-pilot/initial_pass_rates.json`。收集器把服务地址与命令纳入协议比较，迁移时需要独立输出目录及来源记录。
3. 运行同一固定 pilot，按日志验收第一个有限、非零的 `actor/grad_norm`；随后检查首个落盘 checkpoint 能加载，并继续至第 25 次更新机会。保留 batch 16、每题 8 条 rollout、学习率 `3e-6`、最多 50 轮及每 5 步保存策略。记录跳过的空批次、真实非零更新数、reward、checkpoint 路径。桌面并发或运行时版本的调整写入实验记录。[pilot 配置与适配说明](configs/original-rl-pilot-pipeline.json)
4. 对可加载的复现 checkpoint 执行预先固定的 **OSWorld 30 题、ScienceBoard 20 题**。与相同题目的 SFT 基线、发布的 RL reference 对照，列出分母、成功数和基础设施缺测。评测前核实 ScienceBoard 镜像发布状态。公开 agent 使用仓库的 ScaleCUA 适配器，结果按该协议报告。[评测划分与范围](configs/original-pilot/manifest.json)

## 在当前 Notebook 复跑桌面测试

在 Jupyter 单元格中运行下面的命令。使用 Notebook Terminal 时，从 `cd` 那一行开始执行即可。

```bash
%%bash
cd /home/work/aigc_video_research/wangjing/CODE/CUA-RL || exit 1
python3 -u scripts/ais_vm_check.py --image /tmp/ais-qemu-test.dCUYaIED/osworld.qcow2 --vms 1 --timeout 600
```

上面的镜像位于当前 Notebook 节点的临时盘。更换实例后可用 `--image data/osworld-vm/Ubuntu.qcow2` 指向已就位的共享盘镜像。脚本结束后会回收本次 VM，并将报告和截图保存在共享盘的 `runs/ais-vm-checks/`。

## 在独立 AIS 作业用 Entry 测试虚拟机

测试入口在前台启动 QEMU，在作业节点的 `/tmp` 给每台虚拟机创建独立的 qcow2 写入层。基础镜像可以放在共享盘。控制接口使用回环地址上的动态端口，VNC 和 QMP 使用节点内的 Unix socket。宿主机需有 Python 3.9+ 和 QEMU，完整桌面测试另需 Pillow。脚本优先使用系统 QEMU，其次查找共享盘上的 `ENV/cache/ais-qemu-jammy/root` 和原项目的 QEMU 缓存。也可用 `--qemu-prefix` 指定解包目录。[宿主机脚本](scripts/ais_vm_check.py) · [桌面测试内容](scripts/ais_vm_guest_check.py)

将下面任意一条整行填入独立作业的 **Entry / 启动命令**。与 GPU 测试示例一样，`run_env.sh` 先激活 `CONDA_ENV_NAME` 指定的环境、用 PyTorch 打印 GPU 信息，再通过 `exec "$@"` 调用项目脚本。`ais_entry.sh` 自行进入仓库目录并在前台运行，可从任意工作目录启动。先用空盘检查作业能否启动 QEMU，再用共享盘镜像检查桌面。[共享环境脚本](../run_env.sh) · [CUA-RL 入口](scripts/ais_entry.sh)

共享盘有两个同名的 `test-gpu`。当前 Notebook 用短名称激活的是 `ENV/miniconda3/envs/test-gpu`（Python 3.11），下列命令显式选择带 PyTorch 的 `ENV/conda_envs/test-gpu`（Python 3.10）。可以从作业日志的 `which python` 核对实际选中的环境。

**检查作业容器能否启动两个 QEMU 实例。** 此步骤使用小型空盘，实测 QMP、VNC 和进程回收，每台仅用 256 MiB 内存。

```bash
CONDA_ENV_NAME=/home/work/aigc_video_research/wangjing/ENV/conda_envs/test-gpu /home/work/aigc_video_research/wangjing/CODE/run_env.sh /home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh vm-check --host-only --vms 2
```

上述整行已在 Notebook 的 `/tmp` 目录实跑。`run_env.sh` 检测到 PyTorch 2.5.1+cu124 和 1 个 A100 MIG。两台 QEMU 的 QMP 与 VNC 握手和进程回收均通过，命令退出码为 0。[本次入口验证报告](runs/ais-vm-checks/20261123T084729Z-235e00de/report.json)

独立 AIS 作业的 `host_only` 报告为 `passed`。实例 CPU 配额为 8 核，内存上限为 64 GiB，缺少 `/dev/kvm`，实际使用 TCG。两台空盘 VM 均通过 QMP、VNC 握手和进程回收。该报告只记录产出它的实例，作业的总卡数和实例分布需结合 AIS 实例列表核对。[作业实测报告](runs/ais-vm-checks/20261123T091046Z-f0b04088/report.json)

**验收一台真实 OSWorld 桌面。** 基础镜像使用 `data/osworld-vm/Ubuntu.qcow2`。探测可创建 KVM vCPU 时使用硬件虚拟化，否则使用 TCG。若作业要求 KVM，将 `auto` 改为 `kvm`，可在缺少设备时立即得到失败原因。

```bash
CONDA_ENV_NAME=/home/work/aigc_video_research/wangjing/ENV/conda_envs/test-gpu /home/work/aigc_video_research/wangjing/CODE/run_env.sh /home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh vm-check --vms 1 --accelerator auto --timeout 600
```

**检查并发与隔离。** 两台桌面同时开机，在相同 guest 路径写入不同标记。脚本对每台执行快照、改写、回滚，再读取各自的标记。下例总计配置 8 vCPU 和 16 GiB guest RAM，作业还需留出 QEMU、文件缓存和训练进程的余量。可从报告读取两台桌面各自的就绪时间，以及每轮截图加一次控制请求的耗时。

```bash
CONDA_ENV_NAME=/home/work/aigc_video_research/wangjing/ENV/conda_envs/test-gpu /home/work/aigc_video_research/wangjing/CODE/run_env.sh /home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh vm-check --vms 2 --accelerator auto --rounds 5 --timeout 900
```

**检查 ScienceBoard 镜像。** 除桌面输入、网络、快照和重复观测外，这个入口会在 GRASS GIS 里建立 2×2 栅格，计算像元数和均值。实际 ScienceBoard 题目评分仍需通过对应 benchmark 验收。

```bash
CONDA_ENV_NAME=/home/work/aigc_video_research/wangjing/ENV/conda_envs/test-gpu /home/work/aigc_video_research/wangjing/CODE/run_env.sh /home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh vm-check --suite scienceboard --image data/scienceboard-vm/Ubuntu2_scienceboard.qcow2 --timeout 900
```

| 检查项 | 通过条件 |
| --- | --- |
| 桌面就绪、输入与观测 | OSWorld API 返回有内容的 PNG。在真实窗口内点击并输入随机字符串，窗口收到相应事件。另记录多轮截图与控制延迟。 |
| 网络 | guest 能获取宿主机测试页面。此处只测试作业内网络。 |
| OSWorld 应用 | Chrome/Chromium 用独立配置渲染测试页面并返回预期标题。LibreOffice Writer 打开文本并成功生成带 PDF 签名的文件。 |
| ScienceBoard 应用 | GRASS GIS 完成栅格计算，4 个像元、均值为 7。 |
| 快照恢复 | QEMU 保存内存和磁盘状态。改写 guest 文件后加载快照，桌面重新响应，文件恢复原值。报告记录 guest 时钟偏差。 |
| 并发、清理 | 每台 VM 的写入层保有自己的标记。结束时回收本次启动的 QEMU 并清除临时写入层。 |

每次运行在 `runs/ais-vm-checks/<运行编号>/` 保存 `report.json`，每台 VM 单独保存步骤耗时、PNG、QEMU 和串口日志。成功退出码为 0，测试失败为 2。用 `--cpus 4 --memory-mib 8192` 调整每台桌面的配额。若只验证桌面应用，可加 `--skip-snapshot`；这一轮的结果仅适用于冷启动方式。先对目标八卡作业跑一台桌面和双桌面并发，再结合实际模型 rollout 的等待时间确定 worker 数。VM 功能检查可以使用 CPU，八卡训练另需验收 controller、任务评分和一次有非零梯度的更新。

## AIS Notebook 实测结果

基础镜像从旧集群取回，按源端 SHA-256 核验后从节点本地盘启动。共享盘保存报告和截图。单台 OSWorld 分配 4 vCPU 和 8 GiB RAM，冷启动至第一张 1920×1080 桌面截图耗时 141 秒。点击、键入 32 个字符、guest 网络、Chrome 渲染、LibreOffice 导出 PDF 全部通过。3 轮截图加控制各用 6.69、7.33、7.49 秒，包括 PNG 落盘。快照保存、写脏及恢复共耗时 26 秒，结束前写入层实际占用约 3.22 GiB。恢复后 guest 时钟落后约 16 秒，依赖当前时间的任务需要在 worker 的快照恢复流程做时钟校正。[单台 OSWorld 报告](runs/ais-vm-checks/20261123T075130Z-df86c317/report.json) · [桌面截图](runs/ais-vm-checks/20261123T075130Z-df86c317/vm-0/desktop.png) · [项目的时钟校正实现](scripts/snapshot_vm.py)

两台 OSWorld 同时运行时，从启动 QEMU 到首张截图分别为 203 秒和 220 秒。两台均通过点击和键入、Chrome、LibreOffice、文件回滚及跨 VM 标记隔离。每台各 5 轮截图加控制耗时 6.0–7.5 秒，结果包含共享盘 PNG 写入。本轮同时有数据迁移，正式作业可用同一入口复测。初测遇到桌面刚启动时指针触发边角保护，现有探针等待输入框映射，并在保留 PyAutoGUI 保护的情况下定位指针，两台均完成复测。[双机报告](runs/ais-vm-checks/20261123T080658Z-a9c2323a/report.json)

ScienceBoard 使用同样的 4 vCPU 和 8 GiB。从启动 QEMU 到取得 1024×768 桌面截图耗时 169 秒。真实点击输入、作业内网络、GRASS 栅格计算、快照恢复及清理均通过。旧镜像的 guest 命令路径中可找到 Firefox、GRASS 和 ChimeraX，未找到 Chrome/Chromium 或 LibreOffice。[ScienceBoard 报告](runs/ais-vm-checks/20261123T080501Z-9a16bc4c/report.json) · [通用应用探测记录](runs/ais-vm-checks/20261123T075450Z-26dce15f/report.json)

迁移期间，上述实测使用当前开发节点的 `/tmp/ais-qemu-test.dCUYaIED/osworld.qcow2` 和 `/tmp/ais-qemu-test.dCUYaIED/scienceboard.qcow2`。在该节点复跑可用 `--image` 指向对应文件。新 AIS 作业应使用共享盘镜像。OSWorld 文件完整大小为 24,460,197,888 字节，ScienceBoard 为 44,212,551,680 字节。迁移程序完成写入、校验长度和 SHA-256 后才将其发布到约定文件名。[迁移状态](../../RESULT/cua-rl-migration-20261123T0727Z/transfer-status.json)

## 1. 八卡训练作业的候选 Entry 与资源检查

下面是训练入口的调用格式，使用现有 `test-gpu` 环境可检查启动链路。正式 pilot 将 `CONDA_ENV_NAME` 设置为已装齐 CUA-RL 训练依赖的 Conda 环境，挂载共享目录，并选用**一个实例内可见 8 张 A100** 的作业规格。该入口启动一个本地 Ray 集群。示例中的 `run_test_gpu_ddp.sh` 会启动多实例 CIFAR-10 测试。[GPU 测试示例](../run_test_gpu_ddp.sh)

```bash
CONDA_ENV_NAME=/home/work/aigc_video_research/wangjing/ENV/conda_envs/test-gpu /home/work/aigc_video_research/wangjing/CODE/run_env.sh /home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh train
```

在 Notebook 从 `/tmp` 原样运行上面整行，已进入 `AIS GRPO pilot` 预检，训练脚本报告的 Python 路径与所选 Conda 环境一致。预检返回 2。该环境可见 1 个 A100 MIG，缺少 Ray、AgentRL、vLLM、Megatron、Transformer Engine 和 Swift，Frontier 初始成功率文件与可连接的 OSWorld controller 也尚未就绪。

此 Entry 执行 64 题 pilot 的**训练阶段**。使用项目原版 2 卡 rollout、6 卡 actor/reference 和 25 次更新机会。入口使用 Conda 激活后的 `python`，需可导入 Torch、PyYAML、Ray、AgentRL、vLLM、Megatron、Transformer Engine、Swift 及其依赖。AIS 设置的可见 GPU 保持生效。

| 启动前需就绪 | 默认位置或作业环境变量 |
| --- | --- |
| 固定版本的 OSWorld SFT 权重 | `/home/work/aigc_video_research/wangjing/MODEL/THUDM-ScaleCUA-qwen3-vl-osworld-sft`，可用 `CUA_MODEL_DIR` 指向现有副本 |
| 64 题各 4 次 SFT 预跑生成的 Frontier 初始成功率 | `configs/original-pilot/initial_pass_rates.json`，可用 `CUA_FRONTIER_RATES` 指向已有结果 |
| 本作业专用的 AgentRL controller 和 OSWorld worker | `rl` 在本机分配端口并启动服务，核对 `get_indices?name=osworld-pilot` 返回的 64 道题。显式设置 `CUA_CONTROLLER_URL` 可复用已有专用服务。 |

正式训练可用 `CUA_CHECKPOINT_DIR` 指向 AIS 作业能持久访问的权重盘；启动器在该目录下按本次 run 单独保存，并打印可用 GiB。训练配置同时保存模型、优化器及 HF 权重，默认保留两份 checkpoint。2026-11-23 联调时共享盘余量从约 86 GiB 降到 77 GiB，仍有数据迁入；实际所需容量以首个完整 checkpoint 的磁盘占用和保存峰值为准。指标和小型运行记录留在共享仓库。

若共享盘尚无 SFT 权重，可在准备阶段下载一次。该版本与 pilot 的版本锁一致。

```bash
hf download extreme1228/ScaleCUA-qwen3-vl-osworld-sft --revision 406fe37598dc77b452bee1904c43411fbb6c5fad --local-dir /home/work/aigc_video_research/wangjing/MODEL/THUDM-ScaleCUA-qwen3-vl-osworld-sft
```

入口检查失败会在作业日志中列出缺项并返回 2。检查通过后，每次启动建立独立的 `runs/ais/original-grpo-pilot-*/`，保存实际使用的 `training.yaml`、逐步指标 `metrics/`、权重 `checkpoints/` 和训练结果 `training.json`。已有 checkpoint 若需断点续训，应使用原有恢复流程；本入口每次从指定 SFT 权重开始。

2026-11-23 在 Notebook 终端直接运行了 `python3 -u scripts/launch_local_rl.py --ais-pilot`。预检退出码为 2，训练未启动。OSWorld SFT 的 4 个权重分片已到共享盘，写入时按源端 SHA-256 校验，并通过分片完整性检查。Notebook 可见 1 个 A100 MIG，当前 `python3` 缺少 Ray、AgentRL、vLLM、Swift，默认 controller 端口拒绝连接。64 道 pilot 题所需的 256 个 Frontier 预跑已有 242 个不同的题目与轮次组合，还缺 14 个，最终初始成功率文件尚未生成。固定版本的上游源码及 2,049 项公开任务已恢复。[Notebook 预检日志](../../RESULT/cua-rl-migration-20261123T0727Z/ais-pilot-preflight.log)

如只需要确认作业分到了哪几张卡，可以单独使用共享的 `run_env.sh` 和 `pf_wan` 环境做下面的 CUDA 检查。[环境启动脚本](../run_env.sh)

```bash
cd /home/work/aigc_video_research/wangjing/CODE/CUA-RL
nvidia-smi -L
CONDA_ENV_NAME=pf_wan ../run_env.sh python -c '
import torch
count = torch.cuda.device_count()
print("PyTorch 可见 GPU 数量", count)
assert count == 8, f"当前进程可见 {count} 张 GPU，单机八卡作业需要 8 张"
for i in range(count):
    props = torch.cuda.get_device_properties(i)
    value = (torch.ones(1, device=f"cuda:{i}") + 1).item()
    print(i, props.name, round(props.total_memory / 2**30, 1), "GiB", value)
    assert "A100" in props.name and value == 2
'
```

若只显示一个设备，先核对作业的节点数、每节点卡数、MIG 分配和容器内的 `CUDA_VISIBLE_DEVICES`。单机八卡需要同一进程能枚举全部八张卡。

## 2. 准备 OSWorld 镜像

以下是单台桌面测试的步骤，在同一台 AIS 容器执行。Ubuntu 22.04 作业镜像需要提供 `qemu-system-x86_64`、`qemu-img`、SeaBIOS、`hf` 和 `unzip`。开发容器已有 `hf` 和 `unzip`。若缺 QEMU，可在制作 AIS 镜像时安装，或在有 sudo 权限的 Ubuntu 容器中执行以下命令。

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends qemu-system-x86 qemu-utils seabios
qemu-system-x86_64 --version
qemu-img --version
```

基础镜像放在仓库约定的 `data/osworld-vm/Ubuntu.qcow2`，多个作业可复用。首次准备需要容纳约 12.3 GB 压缩包和 24.5 GB 解压文件。下面的 revision 来自仓库版本锁，压缩包 SHA256 来自该 revision 的发布记录。首次下载和解压只需一个作业执行；已有经校验的基础镜像可直接进入第 3 节。[版本锁](configs/sources.lock.json) · [发布文件](https://huggingface.co/datasets/xlangai/ubuntu_osworld/blob/a5d9c3eaae98eebf6e3a0beb84e7e47cf72ae133/Ubuntu.qcow2.zip)

```bash
(
  set -eu
  cd /home/work/aigc_video_research/wangjing/CODE/CUA-RL
  mkdir -p data/osworld-vm/download
  cd data/osworld-vm
  df -h . /tmp
  hf download --repo-type dataset --revision a5d9c3eaae98eebf6e3a0beb84e7e47cf72ae133 \
    --local-dir download xlangai/ubuntu_osworld Ubuntu.qcow2.zip
  echo 'b795b6cd4c69b252c1b4f10150a347795555032501b60fd031751ed09b896712  download/Ubuntu.qcow2.zip' | sha256sum -c -
  if [ ! -e Ubuntu.qcow2 ]; then
    part=$(mktemp .Ubuntu.qcow2.XXXXXX)
    trap 'rm -f -- "$part"' EXIT
    unzip -p download/Ubuntu.qcow2.zip Ubuntu.qcow2 > "$part"
    test "$(stat -c %s "$part")" -eq 24460197888
    mv -n -- "$part" Ubuntu.qcow2
  fi
  test "$(stat -c %s Ubuntu.qcow2)" -eq 24460197888
  qemu-img info Ubuntu.qcow2
)
```

## 3. 开启一台 OSWorld 虚拟机

**终端 A** 保持前台运行。命令为本次启动创建节点本地的写入层，分配 4 vCPU 和 8 GiB 内存，使用用户态网络。默认选择 TCG。若 AIS 已向该容器分配可用的 KVM 设备，先执行 `export CUA_VM_ACCEL=kvm`，下面的探测会实际创建并释放一个 KVM 虚拟 CPU。[仓库 VM 实现](scripts/qemu_runtime.py) · [QEMU 启动参数](https://www.qemu.org/docs/master/system/invocation.html)

```bash
(
  set -eu
  cd /home/work/aigc_video_research/wangjing/CODE/CUA-RL
  base="$PWD/data/osworld-vm/Ubuntu.qcow2"
  test "$(stat -c %s "$base")" -eq 24460197888
  case "${CUA_VM_ACCEL:-tcg}" in
    tcg) accel=(-accel tcg,thread=multi -cpu max) ;;
    kvm)
      PYTHONPATH=scripts python3 -c 'from qemu_runtime import require_kvm; require_kvm()'
      accel=(-accel kvm -cpu host) ;;
    *) echo 'CUA_VM_ACCEL 可选 tcg 或 kvm' >&2; exit 2 ;;
  esac
  vm_dir=$(mktemp -d /tmp/cua-osworld.XXXXXX)
  echo "本次 VM 磁盘和串口日志位于 $vm_dir"
  qemu-img create -f qcow2 -F qcow2 -b "$base" "$vm_dir/disk.qcow2"
  exec qemu-system-x86_64 -machine q35 "${accel[@]}" -smp 4 -m 8192 \
    -drive "file=$vm_dir/disk.qcow2,if=virtio,format=qcow2" \
    -device virtio-vga -device qemu-xhci -device usb-tablet \
    -netdev user,id=n0,hostfwd=tcp:127.0.0.1:15000-:5000,hostfwd=tcp:127.0.0.1:19222-:9222,hostfwd=tcp:127.0.0.1:18090-:8080,hostfwd=tcp:127.0.0.1:18000-:8000 \
    -device virtio-net-pci,netdev=n0,romfile= \
    -display none -vnc 127.0.0.1:17 -monitor stdio \
    -serial "file:$vm_dir/serial.log" -no-reboot
)
```

**终端 B** 打开同一容器。等 Ubuntu 桌面启动后取一张截图。命令返回 PNG 且图中能辨认出桌面，表示 guest 截图服务已就绪。如果作业提供 TCP 端口转发，可将其指向容器内 `127.0.0.1:5917`，用 VNC 客户端查看桌面（显示号 17）。端口仅绑定容器回环地址。

```bash
cd /home/work/aigc_video_research/wangjing/CODE/CUA-RL
mkdir -p runs/ais-vm-check
curl --noproxy '*' -fS --connect-timeout 3 --max-time 15 \
  http://127.0.0.1:15000/screenshot -o runs/ais-vm-check/desktop.png && \
  file runs/ais-vm-check/desktop.png
```

- **关机**　在终端 A 的 `(qemu)` 提示符输入 `system_powerdown`，等待进程退出。若 guest 无响应，输入 `quit` 可立即终止本次 VM。基础镜像可继续使用。要保留本次桌面修改，关机后保存该次 `disk.qcow2` 并保留同一基础镜像；节点临时盘可能随作业回收。
- **转发端口冲突**　若出现 `Could not set up host forwarding rule`，调整冲突的宿主端口，并同步更新客户端。例中 `15000-:5000` 的左侧是宿主端口，右侧是 guest API 端口。VNC 占用时修改显示号，对应端口为 5900 加显示号。
- **有 VNC 但无法截图**　VNC 可在固件阶段就开始应答。通过 VNC 或本次 VM 目录中的 `serial.log` 查看开机进度，待桌面加载后重试 `/screenshot`。KVM 探测失败时，可用 `export CUA_VM_ACCEL=tcg` 走软件模拟。

## 4. 从手工桌面接入 CUA-RL 评测与训练

手工 VM 用来验证 AIS 的镜像、网络和桌面。正式评测的 provider 会为每个任务创建独立的 VM 和写入层，使用自己分配的地址。先关掉手工 VM，再按以下顺序接入项目。[评测入口](scripts/evaluate_sft.py) · [评测 VM 生命周期](scripts/eval_qemu_provider.py)

| 环节 | AIS 上需完成的工作 |
| --- | --- |
| 源码与资产 | 在仓库根目录运行 `python3 scripts/bootstrap_sources.py --data --local-patch` 可恢复固定版本上游、任务和适配补丁。按版本锁准备 OSWorld SFT 权重。ScienceBoard 使用单独镜像，ZIP 成员 `Ubuntu2.qcow2` 应放到 `data/scienceboard-vm/Ubuntu2_scienceboard.qcow2`。 |
| 路径与节点 | 按 AIS 共享根目录设置 `configs/paths.json` 的模型、环境、缓存、源码和实际 worker。检查训练 YAML、pilot JSON 中的绝对路径。单机配置关闭第二个环境节点；CPU 和内存并发从一台 VM 实测起。 |
| 项目 QEMU 与服务 | `qemu_runtime.command()` 使用缓存内的私有 QEMU、加载器和固件；接入时需准备该布局，或为系统 QEMU 增加适配。将 `worker_exec.py` 的旧集群 kubectl 调度、`infra_service.py` 的固定主机名改为 AIS 桌面服务的启动方式。单节点 controller 可使用 `http://127.0.0.1:18520/api`；将 `serve_model.py` 写入状态文件的旧集群 DNS 换成同节点可达的 `http://127.0.0.1:18080/v1`。 |
| A100 运行时 | 旧训练锁使用 Torch cu130。CUDA 13.x 的常规驱动兼容下限为 580；本次开发容器驱动为 550。按八卡作业的实际驱动选配 AIS 镜像和 Torch、vLLM、Megatron、Transformer Engine 组合，验证一次多模态推理、八卡 NCCL 通信及实际训练更新，再扩大并发。[NVIDIA 驱动兼容表](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html#cuda-11-and-later-defaults-to-minor-version-compatibility) |
| 实验顺序 | 在 AIS 上先用冻结 SFT 完成一道 OSWorld 题并取得 verifier 分数。64 题 pilot 先做每题 4 次 Frontier 初始化，再进入最多 25 次 GRPO 更新机会。原配置分配 2 卡 rollout、6 卡 actor/reference；200k rollout 上下文和并发数需要在 A100 上实测显存。旧 `worker-0/1` 的快照验收报告绑定主机，须在 AIS 上重新验证后才能启用快照池。 |

原 pilot 的两台环境 worker 分别允许 32 和 16 台 VM 并发，每台按 4 vCPU、8 GiB 配置。48 台合计配置 192 个虚拟 CPU 和 384 GiB guest RAM，另需训练进程和 QEMU 的资源。八张 A100 决定 GPU 侧的部署方式，桌面并发还要看 AIS 分配的 CPU、主机内存和临时盘。原集群的全流程监督入口 `pipeline_service.py` 和 `original_rl_pipeline.py` 仍绑定旧 worker。第 1 节的 AIS Entry 直接执行训练阶段，在该次运行的 `training.json` 查看 `nonzero_gradient_updates`。[环境 worker 1](configs/osworld-pilot-worker.yaml) · [环境 worker 0](configs/osworld-pilot-worker0.yaml) · [八卡训练配置](configs/qwen3vl-osworld-original-pilot-8gpu.yaml)

在完成 AIS 适配、启动 OSWorld SFT 服务并确认 `/v1/models` 返回目标模型后，可在装好桌面评测依赖的环境里执行以下单题验收。正式 provider 另需可绑定的 5000、9222、8080、8000、5900 端口；如果作业容器已有服务监听通配地址上的这些端口，可为评测使用单独容器，或同步适配 provider 的转发端口和返回给客户端的地址。

```bash
cd /home/work/aigc_video_research/wangjing/CODE/CUA-RL
python scripts/evaluate_sft.py --benchmark osworld --checkpoint osworld-sft \
  --tasks libreoffice_calc/357ef137-7eeb-4c80-a3bb-0951f26a8aff \
  --accelerator tcg --workers 1 --cpus 4 --memory-mb 8192 \
  --proxy-policy direct --recording-mode steps-only
```

输出目录由命令打印。检查其中 `summary.json` 的 `completed_count` 是否为 1，并读取 `tasks[0].score`。得分为 0 表示任务经过判分；`missing_result` 或 `infrastructure_error` 需要结合该次运行的日志排查。
