<h1 align="center">
  <img src="media/videoseek.svg" width="100%" alt="VideoSeek">
</h1>

<p align="center">
  <strong>本地视频问答 Agent</strong><br>
  用中英文提问，点开引用回看原帧。
</p>

<p align="center">
  <a href="media/VideoSeek-demo.mp4"><strong>观看演示</strong></a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/guide.md">文档</a> ·
  <a href="docs/guide.md#mcp-与工作流">MCP</a> ·
  <a href="docs/experiments.md">评测</a>
</p>

[![VideoSeek 工作台。点击第二条引用，播放器跳到第 13 秒，表单显示周三上午。](media/workbench.png)](media/VideoSeek-demo.mp4)

*点击截图观看 38 秒工作台实录。演示使用两段模拟录屏和本地 OCR，带中文字幕，已剪去一段加载等待。*

## 从一个问题开始

> 这次活动报名一开始选的哪场，后来换到了哪场？

VideoSeek 在视频库里找到了两段开头相同的录屏。选中「活动报名-完整.mp4」后，回答里会出现两条可以点击的引用。

| 时间 | 原片中的变化 |
| --- | --- |
| `00:07` | 最初选的是 **周一下午**。 |
| `00:13` | 场次改成了 **周三上午**，此时还没提交。 |
| `00:23` | 再问「报名成功了吗？」，完整录屏显示 **报名成功**。 |

换成只录到「正在处理」的版本，VideoSeek 会说明缺少完成画面。它只能核对视频中出现的内容，无法查询报名系统的后台状态。

## 快速开始

### 用 CPU 体验录屏问答

在 **Windows x64** 上准备 **Python 3.11** 和 **uv**，无需 GPU 或云端密钥。已有运行环境、CLIP 和演示素材时，直接运行 [demo.cmd](demo.cmd)。仅缺部分依赖时，参照[轻量安装](docs/guide.md#轻量安装)。

首次从源码运行时，在新下载的项目根目录打开 PowerShell。以下命令会安装演示依赖和浏览器，下载约 608 MB 的 CLIP 文件，并在本机生成两段模拟录屏。

```powershell
uv venv --python 3.11
uv pip install -r requirements-demo.txt playwright==1.66.1
$py = ".\.venv\Scripts\python.exe"
& $py -m playwright install chromium
& $py -X utf8 -m tools.fetch --clip-only
.\demo.cmd
```

打开[演示工作台](http://127.0.0.1:8733/)，点击「试一次全库提问」。等待选择时可以刷新页面，再从同一任务继续。以后直接双击 [demo.cmd](demo.cmd) 即可。

### 使用自己的视频

按[完整版安装指南](docs/guide.md#1-安装完整版并运行测试)准备本地模型，运行 [start.cmd](start.cmd)，在[视频库](http://127.0.0.1:8732/)里导入 MP4。视频、索引和问答历史保存在本机，演示库与日常视频库相互独立。

- **指定视频**　已经知道来源时，选中视频直接问动作、物体或前后变化。
- **搜索整个库**　让 VideoSeek 查找候选片段。来源相似时，可以先核对缩略图再继续。
- **接入应用**　通过 [HTTP API](docs/guide.md#4-调用接口与管理本地索引) 或 [MCP 工具](docs/guide.md#mcp-与工作流)提交问题、查询进度、确认来源和恢复任务。

## 回答是怎样生成的

1. **定位片段**　用 CLIP 索引查找相关画面。可选的时序模型同时预测片段相关性和起止位置。
2. **按需补看**　Agent 每轮看三帧，默认最多六帧。自然视频由本地 Qwen3-VL 描述画面，操作录屏可用 RapidOCR 读取界面文字。
3. **回到原帧**　把回答中的事实绑定到视频版本和实际解码时间。展开执行记录，可查看取帧、补看、核验和停止的过程。

目前只分析画面，不处理音频。短促动作可能落在采样帧之间，模型也可能看错人物或物体。重要结论请点开引用核对原片。

## 两项可复现的实验

| 问题 | 对照结果 |
| --- | --- |
| 能否更准确地找到事件发生的时段？ | QVHighlights 验证集，给定目标视频。首选时段命中率（R1@0.5）从自适应窗口的 **60.13%** 提升到时序模型的 **65.72%**，模型取三个种子的均值。 |
| 哪些问题可以省去第二次视觉推理？ | TempCompass 自划分的 417 道给定视频选择题。按风险复查与全量复查的最终选项逐题一致，视觉调用从 **834 次降至 673 次**。 |

这两项实验都给定了目标视频。全库问答还可能选错来源，开放式回答也需要逐条核对引用。详见[实验设计与失败案例](docs/experiments.md)。

[系统设计](docs/guide.md#系统设计) · [代码导航](docs/guide.md#代码导航) · [实验与复现](docs/experiments.md) · [指标文件](benchmarks/summary.json) · [迭代记录](docs/iterations.md) · [数据与模型来源](docs/guide.md#数据与模型来源)
