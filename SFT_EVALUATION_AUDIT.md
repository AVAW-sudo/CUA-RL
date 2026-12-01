# SFT 重测前核查 · 2026-11-23 UTC

本次核对了 OSWorld 的 361 份最终尝试日志、两个 SFT 在 ScienceBoard 上各 169 份最终尝试日志，以及 ScienceBoard 的 169 对任务定义。历史分数可以作基线。ScienceBoard 初始化有可复现的缺项，直接拿旧分数与论文最终 RL 分数相减，不能估计 SFT 的复现误差。本次诊断使用独立目录，没有启动新一轮完整模型测评。

## 分数和分母

| checkpoint → benchmark | 计划 / 有分 | 满分 / 部分分 / 零分 | 有分题的平均原始分 | 只把缺分设为 0 或 1，全表平均分范围 |
|---|---:|---:|---:|---:|
| OSWorld SFT → OSWorld，无 Google Drive | 361 / 359 | 169 / 5 / 185 | 48.28% | 48.01%–48.56% |
| ScienceBoard SFT → ScienceBoard | 169 / 162 | 17 / 13 / 132 | 14.23% | 13.64%–17.78% |
| OSWorld SFT → ScienceBoard（跨域对照） | 169 / 163 | 27 / 16 / 120 | 20.76% | 20.02%–23.57% |

本地每题采样一次。论文 Qwen3-VL-8B 最终 RL 的 OSWorld 为 67.7% ± 1.2，ScienceBoard 为 51.9% ± 1.5，报告四次独立运行的平均值。公开结果中未找到与这两个发布 SFT checkpoint 对应的同协议全表分数。跨域对照中，两种 SFT 都有分的 160 题上，OSWorld SFT 为 20.52%，ScienceBoard SFT 为 14.41%，22 题前者较高、10 题后者较高、128 题相同。每题一条轨迹，且两个模型都受任务配置影响。[论文](https://arxiv.org/pdf/2607.11185) · [三轮逐项统计](reports/sft-benchmark-audit-20261123.json)

## ScienceBoard

固定 SCALE-CUA 为 `3929e2fe`，原始 ScienceBoard 为 `21b5eb0f`。169 个题面的文本、169 组原始评分步骤均相同。48 题在转换时缺少具体的初始化操作。本地旧版对 Lean 空 ChimeraX 命令的清理和保留 Mathlib 导入的处理，没有补全以下步骤。

| 领域 | 技术差异 | 这些题在旧专用 SFT 中的结果 |
|---|---|---|
| GrassGIS，33/34 题 | 33 题少切换地图集，24 题还少加载图层，1 题少设置比例尺 | 27 零分、2 部分分、1 满分、3 缺分 |
| Lean，12/26 题 | 少打开命名空间，其中 2 题另缺 4 条定义 | 12 零分 |
| ChimeraX，3/29 题 | 三题分别涉及结构文件下载、AlphaFold 匹配或着色 | 3 零分 |

`GrassGIS_B-01` 要求调整图层透明度。发布版按原配置启动后图层列表为空。原题要求在 `natural_earth_dataset/PERMANENT` 中加载 `countries`。同一干净虚拟机中补回操作后，图层列表含 `countries@PERMANENT`，地图集及只读查询都可回验。客体的地图切换 HTTP 接口有 10 秒内部期限，出现过 HTTP 200、正文 `ERROR`，而 GUI 随后已切换到目标。现在核对运行中的 GIS 配置和实际可见图层。Lean E-02 的文件读回包含 Mathlib、Cardinal 命名空间和四条定义。另外独立走通发布 DesktopEnv 的 reset → evaluate 全链路，桌面为 1280×800，目标图层初始 opacity 为 1.0，空操作返回 0.0，模型调用次数为 0。现有实验证实这两个起点有变化。分数变化需要重新采样才能测量。[原始 B-01](https://github.com/OS-Copilot/ScienceBoard/blob/21b5eb0f1d00898f7de9e84c3d33a87c2f2b3c3e/tasks/VM/GrassGIS/B-01.json) · [修复后实际接口验证](runs/ais-reproduction/sft-setup-final-fu7lfw3m/report.json) · [活动地图集](runs/ais-reproduction/sft-setup-complete-7mc7a7dz/active-mapset.json) · [发布运行器全链路对照](runs/ais-reproduction/sft-official-reset-ss5icikt/report.json)

专用 SFT 另有 15 个计零的轨迹打印了评分器异常，7 题缺分。15 个异常中，11 个与上述 48 题重叠，7 个缺分中有 3 个重叠，合并为 **56 个不同的题**。异常包括空图层索引、变量未设置及符号式转浮点失败。缺目标变量可能就是模型没完成任务，异常标记只供复核。132 个零分中，106 个在日志中走到了第 50 步，86 个在本次已识别的 56 题之外。逐步解析动作后，63 个零分轨迹出现至少 5 个相同的连续动作，其中 42 个位于这 56 题之外。这些循环可用于区分桌面没响应、点击未命中和策略重复。即便给全部 56 题满分、固定其余旧分数，全表也只有 **45.41%**。这个反事实只衡量已找到问题的规模。全新采样时其他题也可能改变。[169 题对照与交集](reports/sft-setup-audit-20261123.json)

`KAlgebra_C-06` 在跨域对照中留下 `p = 7/sqrt(50)`。数值 0.989949493661 与标准值在容差内，发布评分器直接调用 `float()` 后返回零。专用 SFT 在同题的日志是缺少变量 `p`。两条轨迹需要分别处理。专用 SFT 的 C-05 也遇到符号式解析异常，但日志里的表达式值为 0.78779129，题目期望 1.15244833，即便接受等价表达式仍为零分。`Lean_C-05` 的 66,529-token 请求超出了旧服务 65,536 的上限，也只在跨域这轮查到。不能用它们给专用 SFT 加分。[原始 KAlgebra 题](https://github.com/OS-Copilot/ScienceBoard/blob/21b5eb0f1d00898f7de9e84c3d33a87c2f2b3c3e/tasks/VM/KAlgebra/C-06.json) · [历史证据](reports/sft-benchmark-audit-20261123.json)

其余缺分涉及 KAlgebra 坏截图、Celestia 应用状态服务、ChimeraX 文件读取和 GrassGIS 数据库查询。已增加截图解码验证及软失败记录。目标文件不存在、模型关闭程序和基础设施掉线可能呈现相似日志，须结合终态文件、应用存活和独立复评分辨。Celestia、TeXstudio 及 KAlgebra 的题面和原始评分步骤也纳入 169 题核对。

## OSWorld

| 旧题或环节 | 已证实的问题和验证范围 |
|---|---|
| Chrome `e1e75309` | 浏览器恢复分支将整数端口和字符串相加，连续三次失败。缓存中待比较的 PDF 为 6,408,774 字节，旧评分器留下的参考 PDF 只有 14 字节。已修复端口拼接，用模拟首次 CDP 连接失败的 fixture 验证恢复路径和 PDF 返回值。 |
| Chrome `b4f95342` | 打开搜索结果弹窗的代码在 `raise` 之后，后续访问未赋值的 `popup_info`。已修复并验证评分器能从模拟弹窗取回指定文本。外部 recreation.gov 的可用性、页面结构另需实站验证。 |
| Multi-app `02ce9a50` | 评分器调用未导入的 EasyOCR。AIS 的 worker 还缺对应 CPU torchvision 和两个识别所需权重，系统 Torch 动态库会遮蔽 worker 版本。已固定 worker CPU 库优先级，打包离线 OCR，实际评分函数的匹配和不匹配样本分别得到 1 和 0。用旧任务结束同秒保存的 ls.png 离线回放，原题三条 OCR 规则均得 1，OR 总分由 0 变为 1。按原有分母 359 单独修正这一项，均分从 48.28% 到 48.56%。历史汇总保留原值。 |
| VS Code `e2b5e914`、Chrome `f0b971a1` | 前者的 `code --install-extension ms-python.python` 在 120 秒超时，后者在评分时读辅助功能树超时或返回 500。在 AIS 干净客体重放相同扩展安装命令，仍在 120 秒返回 HTTP 500。执行原题的 Chrome 和 socat 两个启动步骤后，CDP 返回 Chrome 130，辅助功能树 HTTP 200。历史任务结束时的树仍待核验。 |
| 任务输入与代理 | 253/361 题的 setup 含下载。447 条下载引用对应 414 个不同 URL，全部指向同一个 Hugging Face 数据集。旧缓存的 414 个输入均与数据集固定版本 e28460ae 的内容哈希匹配，合计 629,504,680 字节。已生成只含初始输入的归档，并将每次运行的评分产物存入各自目录。45 题声明需要代理，旧轮次统一使用 `direct`。网页、登录状态、地区和实时数据是复测时需记录的变量。 |

OSWorld 两个缺分和三个已识别的异常零分全部给满分，旧全表为 **49.40%**。这五题不能单独解释与论文最终 RL 的分差。Workflow 组旧均分 25.19%（93 题），适合在修复后保留为独立分组。[旧图离线复评](runs/ais-reproduction/sft-ocr-regrade-w06eolaa/report.json) · [Chrome 与 VS Code 客体复验](runs/ais-reproduction/sft-osworld-fixture-bws7elm6/report.json) · [评分器正反例](runs/ais-reproduction/sft-verifiers-4pf4tw22/report.json) · [输入资产清单](reports/sft-osworld-setup-assets.json)

## AIS 服务与实测边界

在当前 notebook 的单个 A100 80GB 分区上，使用发布的 ScienceBoard SFT 和四个与 Hub 固定版本 SHA-256 相符的权重分片。冷读共享盘时直接加载非常慢。首次单卡试验还复现系统 flash-attn 与专用 PyTorch 的二进制不兼容。评测服务现使用节点本地已校验分片、隔离 Python 环境和原 tokenizer 适配。私有服务接受一张真实客体截图和合成的长文本，共 **67,314 个输入 token**，成功生成 2 个 token。服务声明最大上下文 200,000，单次实测覆盖 67,314。未测 200,000 实际请求或 8 卡并发。在本次推理配置下 vLLM 报告 KV cache 约 273,776 token。此探针没有给历史超长轨迹重新采分。[真实请求与用量](runs/ais-reproduction/sft-long-context-1z0advnv/report.json) · [固定权重清单](configs/sft-eval-weights.json)

节点冷启动会为单个 SFT 预留约 17.55 GB 权重及所选基准的只读镜像（OSWorld 24.46 GB，ScienceBoard 44.21 GB），再为每个桌面分配临时 overlay。曾有一次直接以共享镜像为底盘的冷启动在 360 秒内未拿到桌面。节点本地底盘多次成功。OSWorld 输入归档已从共享盘按实际 AIS 解包逻辑复验，生成 253 个任务目录、447 个输入路径。评测保留每个 episode 的原始评分结果、异常、是否发出过模型请求及可供离线复评的 verifier-cache。软件回归 50 项通过。

## 复测协议与放行条件

1. 冻结 checkpoint revision、推理端真实模型目录、评测补丁、VM 哈希、任务集合和代理选项。旧对照使用 4 vCPU、8 GiB、TCG、最多 50 步、每步上限 4096 输出 token。OSWorld 桌面 1920×1080、模型图像 1280×720、温度 0.8、top-p 1。ScienceBoard 1280×800、温度 0.4，上游客户端没有发送 top-p，旧服务覆盖为 0.5、top-k 为 20。记录实际请求和服务命令。
2. 两种 ScienceBoard 初始状态分别报告。`released` 使用发布任务配合旧兼容层。`restored` 根据固定原题逐项恢复、有 48 个 SHA 保护的配置，Lean 校验头随初始文件上下文对齐。两个模式均使用新评分器补丁，不能与旧单轮拼接。原始数值和异常分类分别保存。采样开始后即使没有首个动作也不得作为零调用任务自动重试。
3. 正式全表前，先做跨六个科学应用及 OSWorld 的小样本验收，包含原本成功和失败的对照。用相同 checkpoint、解码、显示和任务集合比较 ScienceBoard 两种配置。对网页、VS Code、ChimeraX 在线资源记录客体返回值。先看起点、真实模型请求、可执行动作、终态和评分器正反例，再看命中率。单题验收分数和正式全表分别存档。
4. 全表按 361 / 169 个唯一 ID 核收。缺分时同时报告分子、覆盖率、已有分平均值和缺失敏感性。若目标是与论文最终 RL 对齐，使用同阶段权重和多次独立运行，逐轮报告均值及离散程度。8 个 AIS rank 的 entry 按任务列表切片，先从每 rank 一个桌面起测。正式 8-pod 吞吐和完整跨 rank 汇总仍需单独验收。

首组 ScienceBoard 可固定为 GrassGIS B-01 与 B-13、Lean E-02、ChimeraX A-02、Celestia C-01、KAlgebra A-01 与 C-06、TeXstudio A-01，共 8 题。覆盖六个程序、已有成功对照、部分分和初始化差异。OSWorld 首组可固定为上表五道异常题，再加旧轮满分对照 Chrome bb5e4c0d、Writer 0b17a146 和 OS 94d95f96，共 8 题。样本选择用于诊断，分数单列。

AIS 上 `sft-eval` 为 benchmark 入口。已有的 `frontier` 用于训练集能力探测，`sft-episode` 用于训练链路的单题联调。以下命令用于单 pod 的两题小样本。首次使用需在节点缓存校验镜像。真实作业按 entry 启动。阶段性工件位于 `runs/ais-sft-evaluations/<JOB_ID>/rank-*/`。

```bash
/home/work/aigc_video_research/wangjing/CODE/CUA-RL/scripts/ais_entry.sh sft-eval --benchmark scienceboard --scienceboard-setup restored --tasks GrassGIS/GrassGIS_B-01 Lean/Lean_E-02
```

上述两组已固定为 8 Pod 重测题单，一次 AIS 提交执行 24 次评测。[正式小样本 Entry](AIS_USAGE.md#8-个单卡-pod-的-sft-小样本重测) · [按 rank 分配的题单](configs/benchmarks/sft-audit-8.json)

全量重测沿用相同的两个 checkpoint 和三组评分口径。OSWorld 跑全 361 题，ScienceBoard 的 169 题分别在发布和恢复初始化下各跑一遍，共 699 次。全量入口的八个分片已用官方题单逐项校验；运行结果按新作业的 `JOB_ID` 单独保存。[全量 AIS Entry](AIS_USAGE.md#8-个单卡-pod-的-sft-全量重测) · [提交规格与进度文件](AIS_USAGE.md)

## AIS 作业 23487614 缺分复核 · 2026-11-24

这轮全量测评使用发布的两个 Qwen3-VL-8B SFT 起点。OSWorld 的单题 manifest 记录模型为 `extreme1228/ScaleCUA-qwen3-vl-osworld-sft`，版本 `406fe375`。论文表 2 的 67.7% ± 1.2 对应经过在线 RL 的 Qwen3-VL-8B，每题最多 50 步，四轮独立 rollout。表 2 中的 68.7% ± 0.7 属于 Qwen3.5-9B。两者均独立于本地 SFT 均分。[论文表 2](https://arxiv.org/pdf/2607.11185#page=7) · [本地模型清单](configs/sft-eval-weights.json)

| 任务 | 针对本轮轨迹的核验结果 |
|---|---|
| OSWorld Impress `15aece23` | 运行时成功取回 26,039 字节。提交的 PPTX 末尾缺 ZIP 注释长度字段的两个字节。在副本中补写空注释长度后，39 个成员的 CRC 全部通过。原比较器对提交文件给 0，对未编辑输入给 0，对只移动标题的阳性对照给 1。提交文件中的标题确实下移到 5,400,000 EMU，但文字中多了一个制表符，变成 `Product C\tomparison`。损坏发生在保存或传输链路的哪个环节尚待核对。 |
| ScienceBoard KAlgebra `C-06` | 本轮专用 SFT 的终态截图可见变量 `p = 7/sqrt(50)`，评分日志记录了相同的表达式。原程序调用 `float()` 时抛出异常。将该表达式按数值传给同一条原始谓词，误差约 1.66×10⁻¹³，容差为 10⁻⁶，离线得 1。错误值 0.9 的对照得 0。 |
| ScienceBoard GrassGIS `B-01` 至 `B-10` | 发布配置均缺切换地图集和加载指定图层。逐题用空图层、空窗口重放原谓词，10 题均重现线上首个 `IndexError`。B-01 对已加载图层的透明度 0.5 和 1.0 分别给 1 和 0。B-10 有三个判据。空输入重放能解释错误机制，不能恢复各条模型轨迹在正确初态上的得分。 |
| ScienceBoard GrassGIS `D-01` 至 `D-03` | 在同 SHA-256 的干净客体上，依次执行发布初始化、恢复原题指定地图集与图层。对这两种初态运行同一组三个原题查询，发布配置全部返回 HTTP 500，恢复配置全部返回 HTTP 200 和命令退出码 0。前两题可读取 10 行行政区数据，第三题可读取 3,609 行兴趣点数据。还核对了两套地图集里两个矢量地图的实际文件。实验使用零次模型调用，修复了查询条件，模型得分需在恢复初态下独立采样。[客体查询](runs/ais-reproduction/sft-failures-23487614-8e8AdQSi/grass-vm.json) · [地图文件](runs/ais-reproduction/sft-failures-23487614-8e8AdQSi/grass-map-files.json) |
| OSWorld Chrome `a96b564e`、`82279c77` | 同一 rank、不同虚拟机的截图接口在同一分钟各连续三次读取超时，单次时限 10 秒。前者尚未产生动作，后者已有 4 个动作。日志足以定位到客体观测阶段，不能仅凭这些日志判断共享宿主机的负载。 |
| ScienceBoard Lean，5 题 | 首次检查有 3 题返回 false、2 题读取超时。5 题的备用检查均在题头匹配后启动 `lake build`，经过 120.46–121.49 秒返回 HTTP 500，与发布版客体 `/execute` 的 120 秒子进程时限吻合。原作业未保留编译完成状态，证明是否正确仍待独立编译。[逐题计时](runs/ais-reproduction/sft-failures-23487614-8e8AdQSi/lean-timing.json) |
| 其余待补证 | GrassGIS A-04 在分层工具栏为空时触发取值异常。KAlgebra B-07、D-02 在图形初始化断连，模型动作数均为零。D-01 的变量字典缺少目标 M。ChimeraX 的两条终态轨迹分别遇到命令和文件读取端点返回 HTTP 500。 |

11 月 24 日北京时间 17:15 的快照中，OSWorld 发布配置有 212/361 题取得有效分，均分 48.05%，另有 3 题缺分。与 11 月 19 日历史 SFT 逐题配对，两轮都有分的 211 题本轮为 48.28%，历史为 50.66%。本轮 20 题更高、25 题更低、166 题相同。ScienceBoard 发布配置有 125/169 题取得有效分，均分 15.64%，另有 25 题缺分，其中 GrassGIS 14 题、Lean 5 题、KAlgebra 4 题、ChimeraX 2 题。恢复配置当时尚无结束轨迹。

离线复核单列于报告，正式作业继续写入各 rank 原目录。报告中的 `official_outcomes` 按基准和初态分别统计，`matched_historical_scores` 只对同一题、两次都有分的 OSWorld 轨迹配对。`unscored` 保存按题回查的地址和原始异常。[核查明细](runs/ais-reproduction/sft-failures-23487614-8e8AdQSi/report.json) · [离线复评分与正反例](runs/ais-reproduction/sft-failures-23487614-8e8AdQSi/replay.py)
