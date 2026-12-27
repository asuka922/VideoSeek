# VideoSeek · 运行与接口

[首页](../README.md) · [运行指南](guide.md) · [实验与复现](experiments.md) · [迭代记录](iterations.md)

## 安装与运行

以下命令在仓库根目录的 PowerShell 中执行。已验证环境为 Windows x64、Python 3.11、PyTorch 2.7.1 + CUDA 12.6。需要安装 `uv`，首次下载模型和特征需要网络及数 GB 可用空间。仓库分发源码、文档、演示素材和汇总指标，数据、权重、索引和逐题记录由本地生成。

### 轻量安装

只演示录屏时，可在新目录中使用 CPU 版依赖。需要 Python 3.11 和 uv，另下载约 608 MB 的 CLIP 文件，无需 PyTorch、训练权重或生成模型。若已有运行环境、CLIP 和演示素材，直接运行 `demo.cmd` 即可。已有完整版环境但缺少素材时，保留原环境，只执行下方设置 `$py`、准备浏览器和启动演示的步骤。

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

打开 [视频问答](http://127.0.0.1:8732/)，选择 demo.mp4，问「画面里的人是怎么处理面饼的？」。点击回答下方引用检查原片。右上角查看运行状态。[实验页](http://127.0.0.1:8732/lab) 的历史评测需要相应本地报告。[接口文档](http://127.0.0.1:8732/docs) 列出完整参数。再次启动可使用 [start.cmd](../start.cmd)。

基础版使用 CLIP 自适应窗口和不同来源优先策略。训练版用 `python -m tools.runtime export <新目录>` 导出本地权重，拷到目标机器后用 `python -m tools.runtime install <目录>` 安装。白名单包括原来的 8 个训练产物，以及存在时一并导出的第 9 个 `point.pt`。已存在的不同权重会阻止安装。规划基座另行获取。`python -m tools.runtime status` 只检查文件是否存在，`python -m tools.runtime verify full` 与[本次发布清单](../runtime.json) 逐个比对 41 个文件。重训的权重可能与发布记录不同。切换文件后重启服务。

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

[工具服务](../workflows/server.py) 通过 stdio 提供 `search_videos`、`locate_moments`、`ask_video`、`choose_answer` 和 `start_review`、`read_review`、`continue_review` 七个工具。后三个与网页共用问答任务，恢复时由用户确认候选来源。使用 `python -m workflows.server` 作为 MCP 客户端的启动命令，工作目录设为仓库根目录，使用项目虚拟环境。端口默认为 8732，可用 `VIDEOSEEK_PORT` 指定。

`start_review` 支持 `mode`、`screen_reader`、`budget` 和可选的 `request_key`。同一意图的相同重试复用原键，换问题请用新键。全库先确认。纯文字调用可传 `screen_reader="ocr"`，返回的 `usage` 列出查看帧数、OCR 识别与复用、模型调用和 token。`read_review` 可在断线后读取。`continue_review` 必须用最新版本和已确认的视频 ID。可用完整版运行 `python -m tools.check_mcp --showcase data/showcase --output results/mcp-demo.json` 验证真实 stdio 重连，不占用视觉模型。

[LangGraph 客户端](../workflows/review.py) 在多个来源需要确认时暂停，将候选与进度保存到 SQLite。示例强制单个候选也暂停。恢复时只接受已保存的候选序号。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -X utf8 -m workflows.review start "a person cutting bread" "画面里的人在做什么？" --confirm
$thread = Read-Host "输入上一步输出的 thread 值"
& $py -X utf8 -m workflows.review status $thread
& $py -X utf8 -m workflows.review resume $thread 1
```

输入序号 0 可取消。若工具调用失败，可在恢复服务后执行 `workflows.review retry` 并传入同一个 thread。人工确认路径不参与上面的自动评测。

## 录屏演示

[观看 38 秒操作实录（MP4，中文字幕）](../media/VideoSeek-demo.mp4)　从两个相似来源中选择录屏，点击回答中的时间戳核对前后变化，再用缺少结局的版本测试拒答。演示采用本地 OCR，已剪去一段加载等待。

在已准备好环境的 Windows 电脑上，双击 [demo.cmd](../demo.cmd) 打开[独立演示库](http://127.0.0.1:8733/)。普通视频库使用 [start.cmd](../start.cmd)，两者各自保存索引和历史。首次运行请先完成[轻量安装](#轻量安装)。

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

## 代码导航

| 目录 | 阅读入口 |
|---|---|
| [videoseek](../videoseek/) | [API](../videoseek/app.py) · [检索](../videoseek/retrieval.py) · [问答控制器](../videoseek/review.py) · [事实核验](../videoseek/verification.py) · [任务恢复](../videoseek/tasks.py) |
| [localization](../localization/) | [时序网络](../localization/network.py) · [时段重排](../localization/selector.py) · [引用选帧](../localization/point.py) · [训练](../localization/point_train.py) |
| [sft](../sft/) | [轨迹构造](../sft/build.py) · [动作协议](../sft/protocol.py) · [LoRA 训练](../sft/train.py) |
| [qa](../qa/) | [线上读帧](../qa/point_runtime.py) · [归因对照](../qa/next_evidence.py) · [评分](../qa/next_score.py) · [复查预算](../qa/budget.py) |
| [开放问答实验](experiments.md#给定自然视频的开放问答与补看对照) | [离线控制器对照](../tools/open_qa_eval.py) · [实验性补看策略](../videoseek/active_view.py) · [匿名评阅和计分](../tools/open_qa_score.py) |
| [workflows](../workflows/) | [MCP 工具](../workflows/server.py) · [选片与恢复](../workflows/review.py) |
| [tests](../tests/) | 单元测试、工作流测试和本地实验结果复算 |

## 数据与模型来源

- [QVHighlights / Moment-DETR](https://github.com/jayleicn/moment_detr) 和 [预计算特征](https://huggingface.co/datasets/dpaul06/QVHighlights_preprocessed)
- [TempCompass](https://github.com/llyx97/TempCompass) 和 [视频问答数据](https://huggingface.co/datasets/lmms-lab/TempCompass)
- [NExT-GQA 时间标注](https://github.com/doc-doc/NExT-GQA/tree/63772e0256ad9e34b83d6a108f1ba2041b924607/datasets/nextgqa) 和 [视频镜像](https://huggingface.co/datasets/shuzhig/nextgqa/tree/3fc4ace54d7566f46145ec29138e912e557ae870)
- [CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32)、[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)、[Qwen3-VL-2B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) 和 [llama.cpp](https://github.com/ggml-org/llama.cpp)

数据与模型的使用和分发遵循各自项目的许可。服务默认仅监听本机，索引、媒体、推理记录及工作流状态均保存在本地。
