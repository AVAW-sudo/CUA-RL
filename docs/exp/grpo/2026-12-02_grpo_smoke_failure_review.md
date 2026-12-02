# 16 桌面 GRPO 启动失败与 24 桌面采样故障复盘

2026-12-02，北京时间。最新作业 `23768626` 通过了配置预检和桌面注册，已加载模型、创建 W&B run 并进入首批采样。一次 Chrome 会话和它的重试都在截图时耗尽读取机会，17:01 退出，完成 0/1 次参数更新。新版 GRPO 的首个 checkpoint 仍待实跑验证。

## 各次作业停在了哪里

| 作业 | 配置 | 最后可验证的进度 | 结果与证据 |
|---|---|---|---|
| `23726699`，12 月 1 日 23:02 | 16 桌面，Turn-PPO smoke | 完成 1 次更新，导出 actor | 可用作桌面到 checkpoint 的历史基线；算法和代码版本均与本次 GRPO 不同。[训练回执](../../../runs/ais/verl-turn-ppo-smoke-sbticmho/training.json) |
| `23744985`，12 月 2 日 13:14 | 24 桌面，GRPO 三批计时 | 进入首批 rollout；桌面返回 `task error` | 以 `UnscoredEpisode` 退出。[训练回执](../../../runs/ais/verl-grpo-hgkan2i2/training.json) |
| `23746401`，14:24 | 24 桌面，GRPO 三批计时 | 首批采到截图；同一 guest 的 X11 备用截图也失败 | 完成 0/3 次更新。控制器收到 14 条 `task error` 终态。[控制器日志](../../../runs/ais-desktop-services/worker-umbmwhyk/controller.log) · [训练回执](../../../runs/ais/verl-grpo-8hxman0r/training.json) |
| `23747357`，14:56 | 16 桌面，GRPO smoke | rank 5 的模板虚拟机已有首张截图，评分器热重载截断了 HTTP 响应 | 桌面注册失败，驱动尚未启动。修复后仍要求正、负评分控制用例通过。[rank 5 回执](../../../runs/ais-distributed-rl/job-23747357-9knf04sj/rank-5.json) · [桌面服务回执](../../../runs/ais-desktop-services/worker-t0u8v0er/status.json) · [修复与自检](../../../scripts/ais_verifier.py) |
| `23755109`，15:32 | 16 桌面，GRPO smoke，4 题 × 4 次 | 7 个 worker 注册 16 个槽位。15:31:30 启动驱动，15:32:13 配置合并失败 | 控制器没有创建 rollout 会话。训练目录只有 `agent.yaml` 和 `tasks.parquet`，没有 W&B run 或 checkpoint。[作业回执](../../../runs/ais-distributed-rl/job-23755109-93wuoy67/result.json) · [实际 agent 配置](../../../runs/ais/verl-grpo-smoke-i50vqbbb/agent.yaml) · [控制器日志](../../../runs/ais-desktop-services/worker-9hn_qa1r/controller.log) |
| `23768626`，17:01 | 16 桌面，GRPO smoke，4 题 × 4 次 | 首批 16 条轨迹均已开会话，额外重试一次。两个 `task error` 来自同一道 Chrome 题 | 训练因 `UnscoredEpisode` 退出，0/1 次更新。[配置预检](../../../runs/ais-distributed-rl/job-23768626-cpyybop_/verl-config-check.json) · [训练回执](../../../runs/ais/verl-grpo-smoke-syiwrpmb/training.json) · [W&B](https://wandb.ai/wangjing07/cua-rl/runs/mdqxurfq) |

表内作业回执和日志位于共享工作区的 `runs/`。下文的配置、实现和测试链接指向仓库文件。

## 为什么配置错误花了近七分钟才暴露

作业在 15:25:05 建立分布式运行目录，15:26:21 开始等待全部桌面注册，15:31:30 才启动训练驱动。此前的 `--plan` 读取项目自己的 YAML 并计算采样预算。驱动第一次把它与锁定的 verl Hydra 默认配置严格合并时，才产生下面的异常。旧代码还要等合并成功后才写 `training.json`，因此这次作业回执只剩下驱动退出码 1。

```text
omegaconf.errors.ConfigKeyError: Key 'limit_images' is not in struct
full_key: actor_rollout_ref.rollout.limit_images
```

锁定的 verl 提交 `1d3c1ae` 在 Python 的 `RolloutConfig` 中声明了 `limit_images`，其 vLLM 服务也会将它转成 `limit_mm_per_prompt.image`，但 Hydra 的 rollout YAML 没有这个键。本地用 AIS 解释器重现了相同异常。只声明图像上限后再次合并，又在 `engine_kwargs.vllm.mm_processor_cache_gb` 失败：默认 YAML 把 vLLM 原生选项声明为空字典，它同样继承了严格模式。[rollout 默认配置](../../../third_party/verl/verl/trainer/config/rollout/rollout.yaml) · [rollout 数据类](../../../third_party/verl/verl/workers/config/rollout.py) · [vLLM 参数转换](../../../third_party/verl/verl/workers/rollout/vllm_rollout/vllm_async_server.py)

当前修复在 Hydra 中显式声明图像上限，仅在合并 vLLM 自有参数字典时允许添加键，其余 rollout 字段继续严格校验。rank 0 在 GPU placement 完成后、启动桌面 controller 前，用同一解释器、冻结题单、模型路径和 `compose_config` 先做 CPU 校验，将结果写入本次作业目录的 `verl-config-check.json`。配置失败时，其他 rank 随作业退出。正式驱动也在合并前登记 `training.json`，可保留配置阶段和具体异常。[配置与训练回执](../../../scripts/ais_verl_ppo.py) · [启动顺序](../../../scripts/ais_distributed_rl.py)

## 24 桌面的瓶颈仍需单独验证

`23746401` 的七份 worker 日志共记录 299 次主截图成功、39 次主截图读超时、24 次 X11 备用截图失败。三个每节点 4 桌面的 worker 记录了 15 次备用失败，四个每节点 3 桌面的 worker 记录了 9 次。15 次双读耗尽后的 `/platform` 探针均返回 HTTP 200。worker 记录的 15 个出错会话集中在两道 Chrome 题，`9656a811…` 8 个、`2ad9387a…` 7 个。控制器的 14 条终态与 worker 的 15 条异常来自不同记录点，不能相加。[示例 worker 日志](../../../runs/ais-desktop-services/worker-iqui4_0f/worker.log) · [两道题的历史筛选记录](../../../configs/dataset-screen/reviewed-128-20261202.jsonl)

这说明部分虚拟机仍能响应 HTTP，但未能及时交付新画面。旧日志将 guest 命令超时、脚本错误和响应结构错误合并为同一条消息，因此无法用这批记录判定是 TCG CPU 争用、X11 抓图还是其他 guest 问题。当前补丁记录失败命令的退出码及末尾 400 字符的 stderr；正常的图像输出不会写进异常。基础设施错误继续作为未评分 episode 处理，避免改变 GRPO 同题组内的奖励。[截图恢复逻辑](../../../scripts/ais_osworld_worker.py) · [终局评分与重试](../../../scripts/verl_osworld_loop.py)

## 16 桌面首批采样的失败与修复

`23768626` 的七个桌面 worker 共成功读取 369 张主截图。位于同一个三桌面节点的会话 4 和 17 先后执行 Chrome 字号设置题 `9656a811…`。两次最后一个动作都是点击 guest 坐标 `(34, 63)`，随后主截图读超时、X11 全屏截图命令达到 15 秒上限（退出码 124）、主截图第二次超时，最后的 `/platform` 探针均返回 200。对这两次失败可以确认的是截图超时；仅凭相同点击位置还无法证明是该动作或 CPU 争用导致的。控制器共创建 17 个会话，中止时只收到这两个错误终态。[worker 日志](../../../runs/ais-desktop-services/worker-i11_tpqa/worker.log) · [控制器日志](../../../runs/ais-desktop-services/worker-ft6t6xjp/controller.log)

主读取超时后，工作区中的新路径先用会话的 guest 地址和端口找到它自己的运行中虚拟机，由 QEMU 读取当前显示缓冲区。实测裸 QEMU 帧会缺少鼠标指针，因此另从同一 guest 读取 X11 根窗口尺寸、指针像素与位置，在宿主机合成 PNG。几何尺寸不匹配或恢复出错时继续原有 X11 读取流程。整个过程只重新取图，保持原有动作次数、轨迹预算和未评分样本处理规则。[截图控制器](../../../scripts/ais_osworld_worker.py) · [guest 光标读取](../../../scripts/ais_guest_screenshot.py)

在一台独立的 4 vCPU、4 GiB TCG 虚拟机上，向正式截图入口注入主读超时，分别测试 Chrome 外观设置页和展开的菜单。两个状态下均取得一张与相邻原生截图逐像素一致的 1920 × 1080 PNG；这两次成功恢复各耗时 1.71 秒和 1.45 秒，不含注入的主读超时。静态对照需考虑光标闪烁等界面变化。[回归测试](../../../scripts/test_ais_desktop_lifecycle.py)

本轮桌面与评分器的 17 项回归测试通过，另有 1 项原有 QEMU 模板启动测试通过。三台虚拟机同时从系统盘冷启动时，有一台在 600 秒内未进入桌面；对应控制台仍是 Ubuntu 启动画面。这次冷启动试验没有产生三桌面并发取屏结果。线上 `23768626` 使用暖快照，出错时已执行了真实桌面动作。

随后使用项目的 `build_sft_template` 创建暖快照，在同一宿主机启动 3 台各 4 vCPU、4 GiB 的 TCG 桌面，让三个真实 Chrome 会话同时从正式截图入口恢复。在直接注入主读取超时时，三台分别用 3.405、3.363、3.263 秒得到新画面。第二轮让三个请求实际到达 guest，仅在测试客户端把主读取超时临时设为 50 毫秒，再让恢复与 guest 中的主取屏工作重叠。三台均在首次恢复时取得与相邻原生截图逐像素一致的 1920 × 1080 画面，入口总耗时分别为 5.613、6.350、4.696 秒（含测试的主读取等待）。生产主读取超时仍为 20 秒。这个对照验证了三桌面并发恢复，八卡参数更新仍待验证。

### 复跑三桌面截图测试

在具备 OSWorld 镜像、worker 依赖和 QEMU 的 AIS CPU 主机上，从仓库根目录运行以下命令。`--report` 指向一个新的 JSON 文件。脚本临时创建 3 台各 4 vCPU、4 GiB 的暖启动桌面，在不同的 Chrome 设置页并发触发真实 HTTP 读超时，逐像素比较恢复帧与前后相邻的原生帧。退出时回收虚拟机和临时磁盘。每台桌面的匹配结果、尝试次数及耗时保存在报告中。[测试脚本](../../../scripts/check_grpo_screenshot_recovery.py) · [实机测试结果](grpo-screenshot-recovery-three-guests.json)

```bash
../../ENV/conda_envs/test-gpu/bin/python scripts/check_grpo_screenshot_recovery.py \
  --image data/osworld-vm/Ubuntu.qcow2 \
  --report /tmp/grpo-screenshot-recovery.json
```

## 验证与下一轮实验

- AIS 训练环境的 **31 项回归测试通过**。使用锁定的 verl 和 vLLM 0.19.0，测试覆盖 PPO、Turn-PPO、GRPO 的配置合并，并在实际配置对象上验证 12 图上限、2 GiB 多模态缓存与 CUDA Graph 的捕获尺寸。使用本次冻结的 128 题，在隐藏 GPU 的进程中按 8 个单卡 rank、16 桌面的 GRPO smoke 配置运行启动预检，得到 `passed=true`、`training_batches=1`。[配置回归](../../../scripts/test_verl_osworld.py)
- **启动与评分**：14 项分布式监督和评分器测试通过。八个模拟 rank 验证了配置失败能把原始错误传入作业回执，启动的桌面和训练驱动数均为零。桌面运行环境另有 9 项生命周期与截图测试通过。[分布式测试](../../../scripts/test_ais_distributed_rl.py) · [桌面测试](../../../scripts/test_ais_desktop_lifecycle.py)
- **先验收一次训练更新**：保持 16 桌面，执行下方 entry。依次查看 `verl-config-check.json`、W&B 的第 1 步更新，以及 `training.json` 的 `passed=true` 与 `final_checkpoint`。单步 smoke 可以验证训练链路；随机抽到的 4 题不保证包含上述两道 Chrome 题。
- **再做并发对照**：用相同模型、题单、种子和 16 题 × 8 次的批量，在 16 路取得成功基线后再试 21 路；如需测 24 路，继续使用相同批量。单步 smoke 只有 16 条轨迹，同时最多占用 16 个槽位。对照时记录每节点及每题的读超时次数与总读取次数、备用命令退出码、可评分轨迹数、每个成功更新的耗时。在两道 Chrome 题上复核截图，再判断是否值得提高并发。现有失败记录无法给出新版 GRPO 的加速比。

```bash
CUA_RL_TOTAL_DESKTOPS=16 bash /home/work/aigc_video_research/wangjing/CODE/CUA-RL/AIS_ENTRY.txt grpo --backend verl --smoke
```
