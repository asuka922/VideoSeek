# VideoSeek

**面向本地视频库的多模态问答 Agent** · [实验结果](#实验结果) · [安装与运行](#安装与运行) · [MCP 与工作流](#mcp-与工作流) · [复现实验](#复现实验)

你记得一次操作，却不确定它在哪段录屏、最后是否执行成功。导入 MP4，选择一个视频或整个库，问「提交前最后选定的配送方式是什么？之后页面显示的结果是什么？」。相似来源会先请求确认。每条事实都有可点击的时间戳，点开就能核对画面。只有确认页或进度条时，系统会说明缺少什么证据。

自然视频也可以问「画面里的人是怎么处理面饼的？」。系统只分析画面，无法证明后台交易结果，不处理声音。

本地推理使用 CLIP ViT-B/32 编码视频与文本，Qwen3-VL-2B-Instruct 读取关键帧，RapidOCR 读取界面原文。可选 Qwen2.5-0.5B 工具规划适配器、自训练定位器与跨视频排序器。无需云端模型密钥。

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
- **故障恢复**　FastAPI 与 SQLite 在单机单进程运行。网页和 MCP 共享同一队列，单卡串行执行。保存每个完成步骤，重启后恢复，失败可显式重试。最多 16 个未完成任务，含等待选择的任务。尚未落盘的推理可能重算。
- **短视频选择题**　独立的英文评测分支融合三帧初答、八帧复查、时序语义与光流特征。通过学习初答错误风险决定是否执行第二次视觉推理。

## 实验结果

[可机读的汇总指标](benchmarks/summary.json) 由 [导出脚本](tools/export_metrics.py) 从本地评测报告生成。各行分别衡量工具协议、检索、定位与答案质量，不能互相替代。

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

**跨视频时段排序**使用同一份报告库。先按 10 秒和 40 秒两种尺度召回，再给前三个文件各提两段。模型融合窗口内图文交互、上下文、文件分数和定位信号。三折生成训练候选，按来源隔离。每题最多选两段，至少一段同时满足指定文件和时间 IoU ≥ 0.5 即命中。固定候选时比各看前两个文件的首段多命中 28 题，修复 63、退化 35，按 474 个原始来源重采样的差值区间为 [+0.65, +3.00] 个百分点。固定第一段，仅改变第二次选择时为 487/1,550。与旧系统较强的换源策略比较，改善 18 题，差值区间 [−0.33, +2.64] 个百分点。首选文件命中 516 → 492，保留 `/api/discover` 用于文件搜索，`/api/moments` 用于有限预算选段。这里没有把看片段等同于答对问题。

**同题对照**要求两题来源不同、属于同一素材组、题干和选项顺序相同、正确选项不同。26 组的差值区间 [−3.45, +17.11] 个百分点。全库 417 条中有 187 条存在相同输入对应多个来源的情况，在固定库、无历史、无澄清的确定性 Top-1 协议下，指定文件命中的经验上限为 323/417。

## 安装与运行

以下命令在仓库根目录的 PowerShell 中执行。已验证环境为 Windows x64、Python 3.11、PyTorch 2.7.1 + CUDA 12.6。需要安装 `uv`，首次下载模型和特征需要网络及数 GB 可用空间。仓库只分发源码和汇总指标，数据、权重、索引和逐题记录由本地生成。

### 1. 安装依赖并运行测试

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
& $py -X utf8 -m uvicorn videoseek.app:app --host 127.0.0.1 --port 8732
```

打开 [视频问答](http://127.0.0.1:8732/)，选择 demo.mp4，问「画面里的人是怎么处理面饼的？」。点击回答下方引用检查原片。右上角查看运行状态。[实验页](http://127.0.0.1:8732/lab) 的历史评测需要相应本地报告。[接口文档](http://127.0.0.1:8732/docs) 列出完整参数。再次启动可使用 [start.cmd](start.cmd)。

基础版直接用 CLIP 自适应窗口和不同来源优先策略。部署训练版可在训练机运行 `python -m tools.runtime export <新目录>`，将目录拷到目标机器后运行 `python -m tools.runtime install <目录>`。只转移 8 个训练产物，已存在的不同权重会阻止安装。规划基座另行获取。运行 `python -m tools.runtime status` 检查存在性，`verify full` 与 [本次发布清单](runtime.json) 逐个比对，重新训练的权重可能与本次记录不同。切换文件后重启服务。

**在新目录里做过的验收**　用独立环境安装锁定依赖，复制校验过的公开文件 2,264,400,885 字节和示例视频，不带实验结果或训练权重。真实 HTTP 问答请求 `hybrid`、实际 `original`，明确返回 `adapter_missing`。系统看了 6 帧，回答画面中的手在用刀切面饼，跳转到 119.419 秒复核通过。该次冷问答 18.09 秒，不含依赖安装、文件复制和入库时间。这是单条冒烟，不是吞吐估计。复测时可在准备好示例后单独运行 `python -m tools.check_quick results/fresh.json`，无需另启服务。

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
    & $py -B -m tools.screen_eval data/repro/dev "results/repro/$policy.jsonl" --policy $policy --options '{"early_stop":false}'
    & $py -B -m tools.screen_score data/repro/dev "results/repro/$policy.jsonl"
}
```

6 帧实验禁止提前结束，按相同三帧拼图、原帧 OCR 和预算比较。逐条回答评分要求目标原文、顺序、同一来源和引文时间同时满足。未完成时应拒答，多个可能来源时应先澄清。脚本评分只覆盖界面上可直接核对的文字。真实用户满意度和通用开放问答正确率未测。另可用 `tools.check_support` 诊断文字核验，`tools.demo_regression` 记录公开样片的逐题响应。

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

完成后重启服务，进入 [问答评测与原片回放](http://127.0.0.1:8732/#qa-eval)。另开终端依次运行以下命令。最后一步只导出指定的数值字段。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -X utf8 -m tools.check_quiz
& $py -X utf8 -m tools.check_qa_policy
& $py -X utf8 -m tools.check_mcp
& $py -X utf8 -m tools.export_metrics
```

## 代码导航

| 目录 | 阅读入口 |
|---|---|
| [videoseek](videoseek/) | [API](videoseek/app.py) · [检索](videoseek/retrieval.py) · [问答控制器](videoseek/review.py) · [事实核验](videoseek/verification.py) · [任务恢复](videoseek/tasks.py) |
| [localization](localization/) | [时序网络](localization/network.py) · [区间解码](localization/decode.py) · [列表重排](localization/catalog_train.py) |
| [sft](sft/) | [轨迹构造](sft/build.py) · [动作协议](sft/protocol.py) · [LoRA 训练](sft/train.py) |
| [qa](qa/) | [特征融合](qa/signals.py) · [纠错训练](qa/fit.py) · [复查预算](qa/budget.py) |
| [workflows](workflows/) | [MCP 工具](workflows/server.py) · [选片与恢复](workflows/review.py) |
| [tests](tests/) | 单元测试、工作流测试和本地实验结果复算 |

## 数据与模型来源

- [QVHighlights / Moment-DETR](https://github.com/jayleicn/moment_detr) 和 [预计算特征](https://huggingface.co/datasets/dpaul06/QVHighlights_preprocessed)
- [TempCompass](https://github.com/llyx97/TempCompass) 和 [视频问答数据](https://huggingface.co/datasets/lmms-lab/TempCompass)
- [CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32)、[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)、[Qwen3-VL-2B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) 和 [llama.cpp](https://github.com/ggml-org/llama.cpp)

数据与模型的使用和分发遵循各自项目的许可。服务默认仅监听本机，索引、媒体、推理记录及工作流状态均保存在本地。
