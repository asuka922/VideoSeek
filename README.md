# VideoSeek

**面向本地视频库的多模态问答 Agent** · [录屏演示](#录屏演示) · [实验结果](#实验结果) · [安装与运行](#安装与运行) · [MCP 与工作流](#mcp-与工作流) · [复现实验](#复现实验)

你记得一次操作，却不确定它在哪段录屏、最后是否执行成功。导入 MP4，选择一个视频或整个库，问「提交前最后选定的配送方式是什么？之后页面显示的结果是什么？」。相似来源会先请求确认。每条事实都有可点击的时间戳，点开就能核对画面。只有确认页或进度条时，系统会说明缺少什么证据。

自然视频也可以问「画面里的人是怎么处理面饼的？」。系统只分析画面，无法证明后台交易结果，不处理声音。

本地推理使用 CLIP ViT-B/32 编码视频与文本，Qwen3-VL-2B-Instruct 读取关键帧，RapidOCR 读取界面原文。可选 Qwen2.5-0.5B 工具规划适配器、自训练定位器与跨视频排序器。无需云端模型密钥。

## 录屏演示

[观看 38 秒操作实录（MP4，中文字幕）](media/VideoSeek-demo.mp4)　从两个相似来源中选择录屏，点击回答中的时间戳核对前后变化，再用缺少结局的版本测试拒答。演示采用本地 OCR，已剪去一段加载等待。

在已准备好环境的 Windows 电脑上，双击 [demo.cmd](demo.cmd) 打开 [独立演示库](http://127.0.0.1:8733/)。普通视频库使用 [start.cmd](start.cmd)，两者各自保存索引和历史。首次安装见下方[轻量安装](#轻量安装)。

1. 点击「试一次全库提问」，系统提交「这次活动报名一开始选的哪场，后来换到了哪场？」。两段录屏的开头相同，Agent 暂停请你确认来源。此时刷新页面，仍能继续。
2. 选择「活动报名-完整.mp4」。点击回答中的两条引用，回看第 7 秒的周一下午、第 13 秒的周三上午。展开执行记录查看检索、补看、停止和成本。
3. 依次点「核对完整录屏的结果」和「核对仅有进度的录屏」。两次都问「活动报名成功了吗？」。完整录屏引用第 23 秒的「报名成功」，截断录屏缺少完成页，系统应拒绝推断结果。

问题可以重复画面中的状态词。核验时必须在实际读取的帧里找到对应的高置信度文字框，问句本身不能作为证据。省略字段名时，只在能绑定到同一对象、唯一字段有明确变化且看到了确认阶段时给出前后值。这条路径面向文字清晰的表单，仍受限于 OCR 和字段表述。

演示使用两段本地生成的无声模拟录屏。按钮只提交问题和范围，回答来自当次解码、OCR 和证据核验。复用文字识别结果仍计入帧预算。工作台的「存档」入口仅展示历史示例。

## 系统设计

```mermaid
flowchart LR
    Q[中英文问题] --> P[工具规划与参数校验]
    P -->|事件检索| R[多尺度召回与时段排序]
    P -->|操作录屏| S[界面文字与视觉候选]
    R --> C{是否需要选源}
    S --> C
    C -->|是| H[保存候选并暂停]
    H -->|确认后继续| T[按预算读取实际帧]
    C -->|否| T
    T --> V[累计观察与缺口判断]
    V -->|补看或切换来源| T
    V -->|核验| G{逐条事实有依据}
    G -->|是| A[回答与帧级引用]
    G -->|否| N[说明缺口并保留可确认部分]
    P -->|音频或外部事实| N
```

- **检索与定位**　普通文件检索在前十做重排。问答使用 10 秒和 40 秒双尺度索引，给最多三个文件各提两段，在同一候选池中比较。低动态录屏入库时额外读取两帧，按问题里少见的文字组合筛选来源。索引文字仅用于找文件，不能作为回答证据。
- **工具规划**　用真实检索返回和规则标签构造 400 条弱监督轨迹，拆成 656 个动作。LoRA 训练只监督当前动作与结束标记。默认 `hybrid` 对录屏走界面识别，对自然视频优先用规划器，缺少适配器时由本地视觉语言模型规划。响应中分开记录请求模式、实际模式和回退原因。
- **证据核验**　每轮只看三帧，默认上限六帧，可选三帧或九帧。按显示时间戳解码，逐条绑定文件版本、帧时间和观察。录屏按文字框和时间顺序核对选项与处理结果。自然视频先记录画面，再依据问题判断支持程度。引用有效不保证模型看懂了内容。
- **录屏中的多个对象**　问题指定单号或编号时，每条引用都要核对当前帧的对象。若首轮只看到目标对象的进度，第二轮优先在附近补看。按文字框的相对位置匹配字段和值，等距候选留待核实。明确指定 `mode=screen` 与 `screen_reader=ocr` 可只用本地识字。默认 `auto` 在需要时调用视觉模型，`vlm` 保留图像观察对照。
- **故障恢复**　FastAPI 与 SQLite 在单机单进程运行。网页和 MCP 共享同一队列，单卡串行执行。保存每个完成步骤，重启后恢复，失败可显式重试。最多 16 个未完成任务，含等待选择的任务。尚未落盘的推理可能重算。
- **带原帧引用的选择题**　利用冻结 CLIP 特征和问题，训练一个 2,577 参数的时序模型给候选时刻打分。选三帧或六帧送给本地视觉模型，单次请求给出答案。引用器只能在已经解码的帧中选择，接口保留模型的原始自引时间。
- **短视频选择题**　独立的英文评测分支融合三帧初答、八帧复查、时序语义与光流特征。通过学习初答错误风险决定是否执行第二次视觉推理。

## 实验结果

[可机读的汇总指标](benchmarks/summary.json) 由 [导出脚本](tools/export_metrics.py) 从本地评测报告生成。各行分别衡量工具协议、检索、定位与答案质量，不能互相替代。

### 操作录屏与帧级核验

录屏由本机浏览器生成，分开调试、开发和异布局留出。问题中不提供答案。每条引用需绑定同一来源、原文、顺序和正确时间。连续多单的场景还要求**每个引用帧都显示目标编号**。分母包含拒答和执行失败。

| 验证项 | 对照 | 实测 |
|---|---:|---:|
| 连续三单，开发集有据答对 | 旧版 13/48 | 编号核对与补看 42/48 |
| 开发集引用到其他对象，含 12 道缺号题 | 旧版 29/60 | 0/60 |
| 24 个相似文件，留出集召回完整和截断两来源并暂停 | CLIP 4/48 | 结合文字索引 48/48，隐去标题后 37/48 |
| 连续三单，冻结留出，六帧、同一读取器 | 固定选帧 2/48 | 根据观察补看 10/48 |
| 单次操作，开发集重复提问的实际 OCR 帧数 | 关闭缓存 324 | 开启缓存 144 |

**留出集暴露的缺陷**　双栏表单在 OCR 文本中交错，初版虽看到目标信息，却无法配对。单次操作默认路径只答对 12/48，多单补看仍有 38/48 拒答。改用框的相对位置后，开发集的三种乱序和侧栏干扰回放均从 12/48 恢复至 48/48。原留出样例再检查为单次 48/48、多单 43/48。这两项是**已见问题的回归结果**。缺结局、缺编号、相似来源三组分别 12/12 拒答、12/12 拒答、12/12 澄清。合成表单的表现不能直接推断到真实长录屏。

**本地成本**　固定同一取帧逻辑和 OCR 读取器，缓存开关前后 72/72 份回答状态及事实一致。两次都查看 324 帧，缓存命中 180 次。首次读到陌生画面仍需识字。结构清晰的这批开发题上，纯 OCR 比原先提前停止的视觉路径少 108 次生成调用。视频、模型推理和 OCR 费用分别统计。

### 自然视频的证据帧

使用 [NExT-GQA](https://github.com/doc-doc/NExT-GQA) 的项目自划分。将官方 val 按来源拆为训练 240 个视频 1,409 题和开发 48 个视频 142 题。按预先固定的散列从官方 test 取 160 个视频，每个最多三题，共 469 道五选一。采用项目自定义的严格指标，要求**文件对、选项对、所引实际帧落在标注时间区间内**。时间重合只衡量对齐，不能证明该帧足以推出答案。下表均给定目标视频，每格分母为 469。

| 取帧，每次请求六帧 | 选项对 | 至少一帧覆盖 | 模型自引联合命中 | 同一学习引用器联合命中 |
|---|---:|---:|---:|---:|
| 均匀 | 227 | 382 | 69 | 93 |
| CLIP | 227 | 382 | 77 | 92 |
| 学习取帧 | 228 | 392 | 81 | 97 |

固定学习取帧和答案，只替换引用器，修复 47 题、损失 31 题，联合差值 +3.41 个百分点，按 160 个来源配对重采样的 95% 区间 [−0.43,+7.25]。统一学习引用后，学习取帧相比均匀取帧只多 4 题，区间 [−2.15,+4.03]。这组实验检验了取帧和引用各自的影响，尚不足以断言选项准确率提高。每种方法 469 次逻辑调用、2,814 帧，三组共 1,344 次真实推理，63 次完全相同的输入复用推理结果。

**先从 160 个视频里选一个，再回答**　仅用题干时，首选文件命中 125/469，前三命中 199/469。等权加入所有选项后分别为 132/469、216/469。固定用扩展查询的首选文件，不进行人工澄清，选错文件同样计入分母。

| 取帧，每题六帧 | 文件与选项均对 | 再要求模型自引时间命中 | 再要求学习引用时间命中 |
|---|---:|---:|---:|
| 均匀 | 75/469 | 20/469 | 29/469 |
| 学习 | 70/469 | 25/469 | 28/469 |

最后两列是两种独立的引用方案。统一学习引用后，学习取帧比均匀取帧少 1 题，配对差值的 95% 区间为 [−1.70,+1.07] 个百分点。337 题在选文件时已经出错。实际使用时若知道来源，建议直接选定视频。整套数据的数字也能在 [问答评测页](http://127.0.0.1:8732/lab#qa-eval) 查看，来自 `GET /api/benchmarks` 的发布汇总，与本机逐题记录分开展示。

### 检索、工具调用与短视频选择题

| 任务与数据 | 对照 | 改进后 |
|---|---:|---:|
| 工具路由，120 条留出轨迹 | 4-shot 98/120 | LoRA **116/120** |
| 两步工具名及参数完全匹配，固定检索返回 | 4-shot 9/80 | LoRA **79/80** |
| QVHighlights 时序定位 R1@0.5 | 自适应窗口 60.13% | 联合模型 **65.72%** |
| QVHighlights 视频 R@1，1,519 个候选文件 | 456/1,550 | 重排后 **516/1,550** |
| 首选视频与时段同时命中，时间 IoU ≥ 0.5 | 335/1,550 | **369/1,550** |
| 跨视频两段内联合命中，同一批六候选 | 固定换源 465/1,550 | 学习排序 **493/1,550** |
| 跨版本两段内联合命中，分别用各自的召回器 | 原文件排序后换源 475/1,550 | 新时段排序 493/1,550 |
| 给定目标视频的英文选择题 | 三帧初答 248/417 | 纠错后 **268/417** |
| 同题同选项、答案不同的成对视频，两题都对 | 17/88 对 | 23/88 对 |
| 从 100 个视频中检索，首选来源与答案均对 | 题干检索 43/417 | 选项扩展与纠错 **87/417** |

**时序定位**使用 QVHighlights 官方验证集。R1@0.5 要求首选时段与至少一个标注时段的时间交并比达到 0.5。训练模型的定位成绩为三个随机种子的均值，服务使用单个 `joint-42` 检查点。工具路由在独立构建的轨迹上离线回放，双步测试采用固定历史与候选。

**短视频问答**使用 TempCompass 公开英文选择题的项目自划分。将倒放、拼接等同源变体归组后，训练、开发和留出分别为 917、246、417 题。给定目标视频时修复 59 题、退化 39 题，准确率差值为 +4.80 个百分点，按素材组配对重采样的 95% 区间为 [−3.52, 11.87]。全库测试按题干与所有候选选项等权扩展查询，单独扩展时联合命中为 66/417，再加纠错达到 87/417。这些是项目选择题实验，不能等同于官方榜单或开放式问答正确率。

**复查成本**在相同 417 题上通过本地 HTTP 串行复跑。全量与按需复查均答对 268 题，视觉调用从 834 次降至 673 次，减少 19.3%。相同预算下，整批按低置信度优先复查答对 269 题。风险模型支持单个请求独立决策。

**需要保留全量重排的首选项时**，在实验页选择「按重排分差复查」，或在 `POST /api/quiz` 和 MCP 的 `choose_answer` 传入 `policy="bounded"`。首轮用初答、CLIP 和光流做部分重排。第二次推理仅提供裁剪后的对数概率与投票，能影响任意两项分差的上限为 `2.4 × |概率特征权重| + |投票权重|`。当前分差严格超过上限和数值容差时跳过复查。响应的 `review_bound` 返回候选下标、分差、上限和跳过决定。若跳过，不返回未计算的完整分数。

同一批 417 题，新策略从原片发起 417 次本地 HTTP 请求，与此前逐题保存的全量复查结果比对。最终选项 417/417 一致，用了 702 次视觉调用。跳过的 132 题中，22 题通过部分重排改变了初答。风险策略在这批题上更省调用。分差判定依赖固定首轮特征与当前线性重排结构，只能保证跳过时首选项不受第二次读帧影响。两种策略仍需解码和计算视觉特征，调用数降幅不能直接换算为耗时降幅。

**跨视频时段排序**使用同一份报告库。先按 10 秒和 40 秒两种尺度召回，再给前三个文件各提两段。模型融合窗口内图文交互、上下文、文件分数和定位信号。三折生成训练候选，按来源隔离。每题最多选两段，至少一段同时满足指定文件和时间 IoU ≥ 0.5 即命中。固定候选时比各看前两个文件的首段多命中 28 题，修复 63、退化 35，按 474 个原始来源重采样的差值区间为 [+0.65, +3.00] 个百分点。固定第一段，仅改变第二次选择时为 487/1,550。与旧系统较强的换源策略比较，改善 18 题，差值区间 [−0.33, +2.64] 个百分点。首选文件命中 516 → 492，保留 `/api/discover` 用于文件搜索，`/api/moments` 用于有限预算选段。这里没有把看片段等同于答对问题。

**同题对照**要求两题来源不同、属于同一素材组、题干和选项顺序相同、正确选项不同。26 组的差值区间 [−3.45, +17.11] 个百分点。全库 417 条中有 187 条存在相同输入对应多个来源的情况，在固定库、无历史、无澄清的确定性 Top-1 协议下，指定文件命中的经验上限为 323/417。

## 安装与运行

以下命令在仓库根目录的 PowerShell 中执行。已验证环境为 Windows x64、Python 3.11、PyTorch 2.7.1 + CUDA 12.6。需要安装 `uv`，首次下载模型和特征需要网络及数 GB 可用空间。仓库只分发源码和汇总指标，数据、权重、索引和逐题记录由本地生成。

### 轻量安装

只演示录屏时，可在新目录中使用 CPU 版依赖。需要 Python 3.11 和 uv，另下载约 608 MB 的 CLIP 文件，无需 PyTorch、训练权重或生成模型。若已有完整环境和模型，直接运行 `demo.cmd` 即可。

```powershell
uv venv --python 3.11
uv pip install -r requirements-demo.txt
$py = ".\.venv\Scripts\python.exe"
& $py -X utf8 -m tools.fetch --clip-only
& $py -X utf8 -m tools.runtime verify search
# 有已生成的 data/showcase/samples 时跳过这个分支。
if (-not (Test-Path data/showcase/samples/samples.json)) {
    uv pip install playwright==1.66.1
    & $py -m playwright install chromium
}
.\demo.cmd
```

准备好素材后可离线运行。`samples` 只需两份 MP4 和 `samples.json` 校验清单。首次渲染优先使用 Playwright 配套 Chromium，也可用 `VIDEOSEEK_BROWSER` 指定可执行文件。Windows 缺少配套 Chromium 时会尝试本机 Edge 的临时无头实例。只用现有录屏运行服务不需要 Playwright。

自动验收用 `.\demo.cmd --check results/demo-check.json`。它用临时库测试幂等、暂停、服务重启、恢复、引用时间、完整与缺失结果，不会往你的演示历史写测试问答。再次运行时请指定新的输出文件名。若素材清单与视频不符，可用 `.\demo.cmd --root data/new-showcase` 另建演示目录。

### 1. 安装完整版并运行测试

```powershell
uv venv --python 3.11
uv pip install requests
$py = ".\.venv\Scripts\python.exe"
& $py -X utf8 -m tools.bootstrap torch
uv pip install --find-links data/wheels -r requirements.txt
& $py -X utf8 -m unittest discover -s tests -v
```

无需下载模型即可执行协议、时序解码、任务队列和工作流等测试。依赖实验产物的用例会标记为 skipped，生成产物后可用相同命令完整复测。

### 2. 先运行样例

只看演示记录时，安装依赖后可直接执行下面最后一行启动命令。在首页选择「存档」入口。存档不启动生成模型，也不提供原片。运行一次真实问答则先准备公共模型与示例。

```powershell
& $py -X utf8 -m tools.fetch
& $py -X utf8 -m tools.fetch_runner
& $py -X utf8 -m tools.fetch_vlm
& $py -X utf8 -m tools.runtime verify quick
& $py -X utf8 -m videoseek.video
# 默认使用 Vulkan1。只有一块 Vulkan 设备时可改成 Vulkan0，纯 CPU 设为 none。
# $env:VIDEOSEEK_GPU = "none"
& $py -X utf8 -m tools.launch --port 8732
```

打开 [视频问答](http://127.0.0.1:8732/)，选择 demo.mp4，问「画面里的人是怎么处理面饼的？」。点击回答下方引用检查原片。右上角查看运行状态。[实验页](http://127.0.0.1:8732/lab) 的历史评测需要相应本地报告。[接口文档](http://127.0.0.1:8732/docs) 列出完整参数。再次启动可使用 [start.cmd](start.cmd)。

基础版使用 CLIP 自适应窗口和不同来源优先策略。训练版用 `python -m tools.runtime export <新目录>` 导出本地权重，拷到目标机器后用 `python -m tools.runtime install <目录>` 安装。白名单包括原来的 8 个训练产物，以及存在时一并导出的第 9 个 `point.pt`。已存在的不同权重会阻止安装。规划基座另行获取。`python -m tools.runtime status` 只检查文件是否存在，`python -m tools.runtime verify full` 与[本次发布清单](runtime.json) 逐个比对 41 个文件。重训的权重可能与发布记录不同。切换文件后重启服务。

**新目录验收**　独立安装完整版依赖，使用 `quick` 的公开文件（2,264,400,885 字节）与示例视频，不带本地实验结果或训练权重。通过 HTTP 请求 `hybrid`，实际使用 `original` 并返回 `adapter_missing`。系统看了 6 帧，回答画面中的手在用刀切面饼，跳转到 119.419 秒复核通过。该次问答耗时 10.18 秒，不含安装、入库和此前的检索预热。样本量只有一题。复测可在准备好示例后单独运行 `python -m tools.check_quick results/fresh.json`，无需另启服务。另备好工具规划基座并导入 9 个本地训练文件后，`full` 校验通过 41/41。

### 3. 可选的全量定位训练

```powershell
& $py -X utf8 -m tools.prepare
& $py -X utf8 -m videoseek.features
& $py -X utf8 -m localization.signals
& $py -X utf8 -m localization.train
& $py -X utf8 -m localization.evaluate
& $py -X utf8 -m localization.review_policy
& $py -X utf8 -m videoseek.catalog
& $py -X utf8 -m localization.catalog_train
```

`tools.fetch` 获取示例视频、标注和 CLIP。`tools.prepare` 默认分段下载公开预计算特征，若已有完整压缩包，可执行 `& $py -m tools.prepare .\moment_detr_features.tar.gz`。上述步骤也会生成定位实验页所需的本地结果。

### 4. 调用接口与管理本地索引

| 操作 | 入口与约束 |
|---|---|
| 提交与恢复 | `POST /api/reviews` 返回任务 ID，支持 `Idempotency-Key`。通过 `GET /api/reviews/{id}` 查看状态。 |
| 选择来源 | `needs_input` 时在 `sources` 中选择。向 `POST /api/reviews/{id}/resume` 发送 `video_id` 和当前 `version`。重复版本、已移除来源或已更新索引会返回 409。 |
| 失败与取消 | `POST /api/reviews/{id}/retry` 从上一个检查点重试可恢复错误，最多三次尝试。`POST /api/reviews/{id}/cancel` 取消尚未完成的任务。 |
| 回放 | `facts[].ref` 关联 `citations[].id`，`at` 是帧的显示时间。用 `GET /api/videos/{video_id}/frame?at=秒数` 核对画面。历史任务里的 `outdated` 来源须重新检索。 |
| 同步 | `POST /api/agent` 忙时返回 429，待选时也会保存为可恢复任务。`policy=legacy` 保留原控制器用于对照。 |
| 帧引用选择题 | `POST /api/grounded-quiz` 接收 `video_id`、`query`、2–5 个不同的 `options` 和 `budget=3/6`。`policy` 可选 `uniform/clip/point`，`attribution` 可选 `reader/clip/point`。两者都默认 `point`。额外传标准答案会收到 422。 |

在 [实验页的选择题区](http://127.0.0.1:8732/lab#qa-eval) 展开在线答题，模式选带帧引用的策略。使用给定视频或从全库选一个来源，点击缩略图或答案引文跳转。缺 `point.pt` 时显式返回 `point_missing` 并对所需环节改用 CLIP。`frames` 是已看帧的实际显示时间，`cite` 是其中一项，`reader_cite` 是模型原始选择。传统 `/api/quiz` 仍只接受 2–4 项。

离线执行 `python -m tools.library list` 查看 ID。先关闭本地服务，再执行 `python -m tools.library rebuild <ID>` 重建旧版索引。`remove <ID>` 将索引移出列表，`restore <ID>` 恢复。旧版备份在 `data/index-history`。移出列表保留原片和问答记录，不等于清除本地数据。设置 `VIDEOSEEK_OCR_INDEX=0` 可以关闭入库时的界面文字预采样。

在另一个 PowerShell 窗口请求全库检索与问答。响应中的 `citations` 包含视频 ID、时间区间和帧时间，`trace` 记录工具调用与回退。

```powershell
$body = @{
    video_id = "library"
    query = "Find: Chef makes pizza and cuts it up."
    planner = "original"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8732/api/agent -ContentType "application/json" -Body $body
```

## MCP 与工作流

[工具服务](workflows/server.py) 通过 stdio 提供 `search_videos`、`locate_moments`、`ask_video`、`choose_answer` 和 `start_review`、`read_review`、`continue_review` 七个工具。后三个与网页共用问答任务，恢复时由用户确认候选来源。使用 `python -m workflows.server` 作为 MCP 客户端的启动命令，工作目录设为仓库根目录，使用项目虚拟环境。端口默认为 8732，可用 `VIDEOSEEK_PORT` 指定。

`start_review` 支持 `mode`、`screen_reader`、`budget` 和可选的 `request_key`。同一意图的相同重试复用原键，换问题请用新键。全库先确认。纯文字调用可传 `screen_reader="ocr"`，返回的 `usage` 列出查看帧数、OCR 识别与复用、模型调用和 token。`read_review` 可在断线后读取。`continue_review` 必须用最新版本和已确认的视频 ID。可用完整版运行 `python -m tools.check_mcp --showcase data/showcase --output results/mcp-demo.json` 验证真实 stdio 重连，不占用视觉模型。

[LangGraph 客户端](workflows/review.py) 在多个来源需要确认时暂停，将候选与进度保存到 SQLite。示例强制单个候选也暂停。恢复时只接受已保存的候选序号。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -X utf8 -m workflows.review start "a person cutting bread" "画面里的人在做什么？" --confirm
$thread = Read-Host "输入上一步输出的 thread 值"
& $py -X utf8 -m workflows.review status $thread
& $py -X utf8 -m workflows.review resume $thread 1
```

输入序号 0 可取消。若工具调用失败，可在恢复服务后执行 `workflows.review retry` 并传入同一个 thread。人工确认路径不参与上面的自动评测。

## 复现实验

重训会改写本地输出。先关闭占用显存的服务，保留需要对比的旧权重与结果。以下命令沿用安装步骤中的 `$py`。

### 工作台、暂停恢复与录屏对照

使用本机合成输入渲染独立的浏览器界面，不读取业务数据库，不需要其他项目。调试、开发、报告三组的标题和字段不重合，报告组使用不同样式。脚本保存本地 MP4、问题和评分标签，应用只接收问题与可见范围。新实验请选择空目录。

```powershell
uv pip install playwright==1.66.1
& $py -m playwright install chromium
& $py -B -m tools.screen_fixture data/repro pilot
& $py -B -m tools.screen_fixture data/repro dev
& $py -B -m tools.check_timing data/repro/dev
& $py -B -m tools.check_reviews_http data/repro/pilot results/repro/service
& $py -B -m tools.check_ui data/repro/ui --pilot data/repro/pilot --real
& $py -B -m tools.check_screen_gallery data/repro/dev results/repro/gallery.json
& $py -B -m tools.check_screen_gallery data/repro/dev results/repro/no-title.json --mask-title
foreach ($policy in 'uniform','static','adaptive') {
    & $py -B -m tools.screen_eval data/repro/dev "results/repro/$policy.jsonl" --policy $policy --options '{"mode":"screen","screen_reader":"ocr","early_stop":false}'
    & $py -B -m tools.screen_score data/repro/dev "results/repro/$policy.jsonl"
}
```

固定六帧对照关闭提前停止，按相同原帧 OCR 和预算比较。逐条回答评分要求目标原文、顺序、同一来源和引文时间同时满足。未完成时应拒答，多个可能来源时应先澄清。设置 `VIDEOSEEK_OCR_CACHE=0` 可关闭引擎内缓存。另可用 `tools.check_support` 诊断文字核验，`tools.demo_regression` 记录公开样片的逐题响应。真实用户满意度和通用开放问答正确率未测。

连续编号、变更和结果共用同一时间线。下一组命令只用开发录屏，对照固定选帧与按缺口补看。`tools.check_layout` 复用之前的 OCR 框检查顺序扰动，不产生新的模型调用。需要新的留出核查时把生成器与目录中的 `dev` 改成 `report`。当前源码已包含双栏修复。

```powershell
& $py -B -m tools.check_layout data/repro/dev results/repro/adaptive.jsonl results/repro/layout.json
& $py -B -m tools.screen_chain data/repro/chains dev
$d='data/repro/chains/dev'
$r='results/repro/chains'
foreach ($p in 'static','adaptive') {
    & $py -B -m tools.screen_eval $d "$r/$p.jsonl" --policy $p --options '{"mode":"screen","screen_reader":"ocr","early_stop":false}'
}
& $py -B -m tools.chain_audit $d "$r/audit.json" "$r/static.jsonl" "$r/adaptive.jsonl"
```

### 训练与复现帧引用选择题

安装完整版与 quick 模型，准备带 libx264 的 FFmpeg 并放在 PATH。少量 VP6 视频需要转码，其余尽量仅转封装视频轨。下列命令使用新的实验目录。`tools.study_lock` 需要 CLIP 三个文件、本节训练的 `point.pt`、全量定位的 `joint-42.pt` 和下一节的 `selector.pt`。如要完整复现全库实验，先完成定位与时段排序的训练或安装对应权重。已安装 `point.pt` 时请保留备份，脚本不会自动替换服务权重。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONUTF8='1'
$root='data/repro/next'
$fit='data/repro/fit'
foreach ($split in 'fit','dev') {
    & $py -B -m qa.next_data $split --root $root
    & $py -B -m qa.next_index "$root/$split"
}
& $py -B -m localization.point_train $root $fit
& $py -B -m localization.point_audit train $root data/repro/controls
$chosen = (Get-Content "$fit/selection.json" -Raw | ConvertFrom-Json).candidate
$w = Join-Path $fit $chosen
if (Test-Path models/point.pt) { throw "请先备份已有 point.pt，或使用新目录" }
Copy-Item -LiteralPath $w -Destination models/point.pt
& $py -B -m tools.study_lock data/repro/frozen.json
& $py -B -m tools.study_lock data/repro/frozen.json --verify
& $py -B -m qa.next_data report --root $root
$d="$root/report"
$r='results/repro/next'
& $py -B -m qa.next_index $d
& $py -B -m qa.next_gallery $d "$r/gallery.jsonl"
& $py -B -m localization.point_audit audit $d $fit data/repro/controls "$r/grid.jsonl"
& $py -B -m qa.next_policy $d "$r/direct.jsonl" --weights $w --policies uniform6 clip6 point6
& $py -B -m qa.next_score $d "$r/direct.jsonl"
& $py -B -m qa.next_evidence $d "$r/direct.jsonl" "$r/direct_evidence.json" --weights $w
& $py -B -m qa.next_policy $d "$r/gallery_read.jsonl" --weights $w --policies uniform6 point6 --gallery "$r/gallery.jsonl" --variant expanded
& $py -B -m qa.next_score $d "$r/gallery_read.jsonl"
& $py -B -m qa.next_evidence $d "$r/gallery_read.jsonl" "$r/gallery_evidence.json" --weights $w
& $py -B -m tools.check_grounded results/repro/grounded.json --browser
```

训练比较线性、逐帧 MLP 和时序卷积，各 3 个种子。使用区间与两秒网格的重叠监督，结合时间分布损失与逐格二分类损失。按开发集平均损失选模型族，固定用种子 42。`point_audit` 另做位置、去显式位置及反向特征控制。`next_policy` 仅读取视频、题干、候选项和检索预测。`next_score` 单独读取答案和时间区间，`next_evidence` 只在实际查看过的帧上重选引用。每次运行指定新的预测路径，完全相同的请求可复用缓存。`tools.check_grounded --browser` 另需 Playwright 与已入库的公开 `demo.mp4`。

### 训练与复核跨视频时段排序

先完成第 3 步的全量数据准备和原版训练。以下流程单独保存候选、折外模型、损失曲线、固定种子、开发集选择和原始输出。新实验使用空目录。`models/selector.pt` 与训练时的 joint-42 权重配对，更新后重启服务。已有权重时先另存。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$root = "data/v2/moments"
& $py -X utf8 -m localization.folds $root
& $py -X utf8 -m localization.mine $root train
& $py -X utf8 -m localization.mine $root dev
& $py -X utf8 -m localization.selector_train $root
& $py -X utf8 -m localization.freeze $root
& $py -X utf8 -m localization.mine $root report
& $py -X utf8 -m tools.check_selector $root results/v2
if (Test-Path models/selector.pt) { throw "请先备份已有的 selector.pt" }
Copy-Item "$root/selector.pt" models/selector.pt
& $py -X utf8 -m tools.check_moments_http results/v2
```

训练 6,550 问中，1,719 个候选池含正例。只在这些池计算多正例列表损失，所有池参与覆盖辅助监督。开发集 668 问，线性、无序池化、时序卷积各跑 3 个种子。每次用开发损失选轮次，另在开发集校准召回先验，第一段命中不得低于固定基线。冻结后再构建报告池。打乱时间顺序没有稳定降低卷积结果，最终使用 8,678 参数的池化模型。覆盖头未用于判断开放问题能否回答。HTTP 验证工具使用临时目录和随机本地端口，两个接口各发 1,550 个真实请求。

### 工具调用微调与回放

依赖前述定位器和回看策略。LoRA 训练需要支持 BF16 的 CUDA GPU。

```powershell
& $py -X utf8 -m tools.bootstrap
& $py -X utf8 -m sft.build
& $py -X utf8 -m sft.train
& $py -X utf8 -m sft.evaluate
& $py -X utf8 -m sft.fewshot
& $py -X utf8 -m tools.check_evidence
```

重启服务后可在 [工具调用对比](http://127.0.0.1:8732/#sft) 和 [定位与检索](http://127.0.0.1:8732/#evidence) 中查看回放。`planner` 可切换为 `base`、`sft` 或 `hybrid`。

### 短视频选择题与复查策略

```powershell
& $py -X utf8 -m qa.prepare
& $py -X utf8 -m qa.collect
& $py -X utf8 -m qa.cache
& $py -X utf8 -m qa.review
& $py -X utf8 -m qa.fit
& $py -X utf8 -m qa.evaluate
& $py -X utf8 -m qa.gallery
& $py -X utf8 -m qa.audit
& $py -X utf8 -m qa.budget
& $py -X utf8 -m qa.ablation
& $py -X utf8 -m tools.check_pairs results/v2/pairs.json
```

初答和复查按题号续跑，特征按视频缓存。更换模型、采样或提示词前，请另存旧的 `results/qa/` 与 `data/qa/features/`，然后从 `qa.prepare` 重新开始。运行期间不需要启动网页服务。

完成后重启服务，进入 [问答评测与原片回放](http://127.0.0.1:8732/lab#qa-eval)。另开终端执行以下命令。最后一步需要默认结果目录中的定位、检索、工具回放、短视频评测和在线复查结果。它将本地汇总写到独立路径，保留随源码发布的数据。`results/repro` 等自选目录下的报告请直接查看对应的 `*.metrics.json`。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -X utf8 -m tools.check_quiz
& $py -X utf8 -m tools.check_qa_policy
& $py -X utf8 -m tools.check_mcp
& $py -X utf8 -m tools.export_metrics --output results/repro/metrics.json
```

在完成上述短视频训练和 HTTP 对照后，可单独运行以下两步。第一步仅用训练与开发集比较额外正则化的成本和准确率，不覆盖线上权重。第二步启动临时本地服务，使用原片复测分差策略并对照两份历史 HTTP 记录。输出目录需为新路径。

```powershell
& $py -B -m qa.exit_train data/repro/exit
& $py -B -m tools.check_bounded results/repro/bounded
```

## 代码导航

| 目录 | 阅读入口 |
|---|---|
| [videoseek](videoseek/) | [API](videoseek/app.py) · [检索](videoseek/retrieval.py) · [问答控制器](videoseek/review.py) · [事实核验](videoseek/verification.py) · [任务恢复](videoseek/tasks.py) |
| [localization](localization/) | [时序网络](localization/network.py) · [时段重排](localization/selector.py) · [引用选帧](localization/point.py) · [训练](localization/point_train.py) |
| [sft](sft/) | [轨迹构造](sft/build.py) · [动作协议](sft/protocol.py) · [LoRA 训练](sft/train.py) |
| [qa](qa/) | [线上读帧](qa/point_runtime.py) · [归因对照](qa/next_evidence.py) · [评分](qa/next_score.py) · [复查预算](qa/budget.py) |
| [workflows](workflows/) | [MCP 工具](workflows/server.py) · [选片与恢复](workflows/review.py) |
| [tests](tests/) | 单元测试、工作流测试和本地实验结果复算 |

## 数据与模型来源

- [QVHighlights / Moment-DETR](https://github.com/jayleicn/moment_detr) 和 [预计算特征](https://huggingface.co/datasets/dpaul06/QVHighlights_preprocessed)
- [TempCompass](https://github.com/llyx97/TempCompass) 和 [视频问答数据](https://huggingface.co/datasets/lmms-lab/TempCompass)
- [NExT-GQA 时间标注](https://github.com/doc-doc/NExT-GQA/tree/63772e0256ad9e34b83d6a108f1ba2041b924607/datasets/nextgqa) 和 [视频镜像](https://huggingface.co/datasets/shuzhig/nextgqa/tree/3fc4ace54d7566f46145ec29138e912e557ae870)
- [CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32)、[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)、[Qwen3-VL-2B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) 和 [llama.cpp](https://github.com/ggml-org/llama.cpp)

数据与模型的使用和分发遵循各自项目的许可。服务默认仅监听本机，索引、媒体、推理记录及工作流状态均保存在本地。
