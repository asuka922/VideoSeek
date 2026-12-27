# VideoSeek · 实验与复现

[首页](../README.md) · [运行指南](guide.md) · [实验与复现](experiments.md) · [迭代记录](iterations.md)

## 实验结果

[可机读的汇总指标](../benchmarks/summary.json) 由 [导出脚本](../tools/export_metrics.py) 从本地评测报告生成。各行分别衡量工具协议、检索、定位与答案质量，不能互相替代。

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

## 复现实验

重训会改写本地输出。先关闭占用显存的服务，保留需要对比的旧权重与结果。在仓库根目录按[完整版安装步骤](guide.md)配置环境，再执行 `$py = ".\.venv\Scripts\python.exe"`。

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

### 给定自然视频的开放问答与补看对照

这是离线开发工具，复用同步控制器。A 走默认规划、检索、观察和核验。B 均匀取六帧，Bplus 在首次观察前固定检索候选，二者各直接回答一次。F 与 A 共用首轮状态，只将第二次取帧换为固定策略。早停题保留共同输出。Bplus 遇到概览时用全片均匀点，普通候选不足时按时间顺序补未用的均匀点。F 遇到概览或候选耗尽时沿用控制器的固定补集。

在仓库根目录使用完整版依赖与本机已核验的 CLIP、联合定位、时段排序、工具规划器和视觉模型。自行准备有使用权限、按源隔离的开发视频。每次运行选择新的索引和输出目录。

- `inputs.jsonl` 每行只含匿名 `qid`、`video_id` 和 `query`。视频 ID 为本机 MP4 文件的 SHA-256 小写十六进制。
- `sources.jsonl` 每行只含 `video_id` 和本机 `file` 路径，正好覆盖问题涉及的来源。不要放入答案、选项或区间。

```powershell
$py = '.\.venv\Scripts\python.exe'
$d = 'data/repro/open'
$r = 'results/repro/open'
& $py -B -X utf8 -m unittest tests.test_open_qa tests.test_active_view -v
& $py -B -X utf8 -m tools.open_qa_eval --inputs "$d/inputs.jsonl" --sources "$d/sources.jsonl" --home "$d/home" --methods A B Bplus F --budget 6 --seed 42 --output "$r/run"
& $py -B -X utf8 -m tools.open_qa_score blind --pred "$r/run" --seed 2026 --output "$r/review"
```

默认仅记录轨迹与开销。查看 `review/private/diagnostics.json`，分开核对动作名、请求时刻、实际帧和图像内容。成本中的 `logical` 包含独立执行所需的共同前缀，`incremental` 只含实际新增调用。视觉模型的文本和图像请求一起统计 token，规划器用量单列。程序串行执行且共用运行时，耗时不能当作线上延迟。评阅只使用 `review/blind/` 中的材料，不提供方法映射。原片、引用帧和逐题输出均留在本机。

需要计分时，预测前须由人完整观看并核准独立的 `gold.jsonl`。每行含 `qid, video_id, group, subject, answerable, facts, acceptable, intervals, ordered, reason, reviewer, approval`，其中 `approval` 为 `approved`，时间单位为秒。将文件 SHA-256 小写值作为 `--approved-sha256` 追加到**首次推理命令**。推理进程不接收标注文件。未事先核准的运行不能追认得分。

打乱后按匿名号填写 `ratings.template.jsonl` 的副本，保持每行的 `run_sha256` 不变，不要填入方法名或原题号。分别判断全部必要事实正确、引用帧充分、无据断言和正确拒答四个布尔字段，不适用填 `false`。记录评阅人、理由、争议与裁决。核对的是实际原帧，时间落窗本身不构成事实支持。运行 `& $py -B -X utf8 -m tools.open_qa_score score --pred "$r/run" --gold "$d/gold.jsonl" --ratings "$r/ratings.jsonl" --output "$r/score"`。主分母包括所有冻结可答题，缺证据题另报。失败和截断均不算合规拒答，变化题要求两个有序引用。三组配对差均按 A 减对照计算。

直接法默认用 `--direct-format split` 分开生成事实和帧号。可选的 `--direct-format bound` 将每个槽位约束为 `帧号|事实` 或 `none`，再按相同规则校验来源、实际时刻与引用顺序。该开关只供离线协议验证。比较前选定一种格式，保留失败，不能逐题选更好的输出。格式合法不能证明事实正确。

可选的六法实验将命令中的方法列表换成 `--methods A B Bplus F G K`。仅供指定视频的离线开发，工作台默认行为不变。[实验策略](../videoseek/active_view.py)让 G 和 K 共用按问题读图的首轮及早停决定，第二轮都用原通用读图器。K 按索引相关性、画面差异和时间间隔选帧，G 还使用首轮发现的缺口。用 `active_pairs` 查看 G 减各对照，只有 G 与 K 隔离了补看反馈。六法模式下，F 和 K 对相应分支同一位置的完全相同模型请求复用输出，见 `paired_replays`。逻辑时间补入被复用的实测调用时间，不代表独立实跑延迟。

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

先完成[运行指南](guide.md)第 3 步的全量数据准备和原版训练。以下流程单独保存候选、折外模型、损失曲线、固定种子、开发集选择和原始输出。新实验使用空目录。`models/selector.pt` 与训练时的 joint-42 权重配对，更新后重启服务。已有权重时先另存。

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

重启服务后可在 [工具调用对比](http://127.0.0.1:8732/lab#sft) 和 [定位与检索](http://127.0.0.1:8732/lab#evidence) 中查看回放。`planner` 可切换为 `base`、`sft` 或 `hybrid`。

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
