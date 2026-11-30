# Agent 输出流水线（从 loop 到终端）

本文档追踪 agent 运行期间产生的所有输出——流式正文、扩展思考、`tool_call` 通知、
diff/命令预览、hook 结果、slash 执行结果、cron 提示、确认/提问——从产生到最终在终端
被渲染的完整旅程。

**核心结论：agent loop 与前端之间隔着一层 wire 事件通道（`agent_code/wire.py`）。loop
与工具层只 `wire.send()` 结构化事件——不碰终端、不知道前端存在；前端是纯事件消费者，
收到事件才决定怎么渲染（着色、折叠、diff 样式、行格式全是消费端职责）。借鉴 kimi-cli
的 UI ↔ agent loop 解耦架构。**

```
              ┌──────────────────────────────────────────────────────┐
              │ worker 线程（agent.py / tool_execution.py）           │
              │                                                      │
 流式正文 ────▶ wire.send(TextDelta(原文))       不攒行，原文直发        │
 流式思考 ────▶ wire.send(ThinkingDelta(原文, at))                     │
 通知行   ────▶ wire.send(Line(text, markup))                         │
 工具开始 ────▶ wire.send(ToolCallStarted(...))                       │
 工具结束 ────▶ wire.send(ToolCallCompleted(...))                     │
 预览     ────▶ wire.send(DiffPreview / CommandPreview)               │
 压缩     ────▶ wire.send(ContextCompacted(...))                      │
 turn 边界 ───▶ wire.send(TurnStarted / TurnEnded)                    │
              └──────────────────────┬───────────────────────────────┘
                                     │ 结构化事件（唯一边界）
              ┌──────────────────────┴───────────────────────────────┐
 one-shot     │                                      REPL (Textual)  │
 _ConsoleWireSink（同步）                         _worker_sink（worker）│
   │ 逐事件 print                                  │ queue.put +
   │                                               │ call_from_thread
   ▼                                               ▼（合并唤醒）
 Rich Console → 终端                          _drain_events（UI 线程）
                                                 ├─ TranscriptSink.handle_batch
                                                 │   ├─ TextDelta → LiveArea.feed_stream
                                                 │   │             → 已闭合段落 OutputChunk
                                                 │   ├─ ThinkingDelta → ThinkingItem
                                                 │   ├─ ToolCallCompleted → ToolCallItem
                                                 │   └─ 其余 → event_to_chunks
                                                 ├─ BlockLog.append_item
                                                 │   ├─ TextBlock
                                                 │   └─ StepBlock
                                                 │       → ThinkingBlock / ToolCallBlock
                                                 └─ LivePanel.update(render_live(...))
```

**终端所有权模型（Textual）**：REPL 由 `AgentApp`（Textual `App`）接管屏幕。界面是
一个垂直栈：`BlockLog`（会话历史与流式正文，`VerticalScroll`）→ `LivePanel`（进行中状态）
→ `QuestionLine`（待确认问题）→ `OptionList`（补全/选项菜单）→ `PromptInput`（多行输入）
→ `HintBar`（快捷键提示）→ `StatusBar`（状态栏）。**已提交内容与流式生长中的当前段落不是写进终端原生
scrollback，而是 mount 成 `BlockLog` 里的 widget**；`LivePanel` 只装 spinner /
活动工具名 / 待批准预览，随事件批重绘。输入区、Live 区、状态栏互不抢占：输入框高度随内容增长，
因此流式输出永远不会把用户正在输入的行顶掉。

`run_interactive_shell` 以 `app.run(inline=False, inline_no_clear=True)` 启动（当前入口是
Textual 标准全屏驱动，退出后由终端恢复原屏幕；`INLINE_PADDING = 0` 与样式里的
`Screen:inline` 是切到 inline 模式时用的）。`TEXTUAL_DISABLE_KITTY_KEY=1` 在 driver 启动
前设置：kitty keyboard protocol 会把输入法的提交文本编码成超长 key report，Textual
解析时丢弃，导致中文/日文输入失效；普通 xterm 编码则正常。

---

## 1. wire 通道（`agent_code/wire.py`）

事件类型（frozen dataclass）：

| 事件 | 语义 | 生产点 |
|---|---|---|
| `TextDelta(text)` | 模型流式正文增量（**不攒行**） | `agent.py` stream 循环 |
| `ThinkingDelta(text, at)` | 扩展思考增量；`at` 是 `time.monotonic()` 时间戳，前端用首尾差算思考时长 | `agent.py` stream 循环 |
| `Line(text, markup)` | 一行完整通知（continue/final/hook/compacted/plan rejected 等） | `agent.py::emit` / `tool_execution.py` |
| `PromptEcho(text)` | 用户/cron 输入回显块（可多行；REPL 整行满宽高亮） | REPL / cron 路径 |
| `ToolCallStarted(call_id, name, args_preview, args_full)` | 工具调用开始；`args_preview` 已截断，`args_full` 是展开详情用的有界全文 | `tool_execution.py` |
| `ToolCallCompleted(call_id, name, is_error, outcome, result)` | 工具调用结束；`outcome` 区分 `declined` / `skipped`，`result` 是展开详情用的有界观察 | `tool_execution.py` |
| `DiffPreview(path, old, new)` | 文件写入/编辑的 diff 预览（原文，前端着色） | `tool_execution.py::_handle_ask` |
| `CommandPreview(command)` | 待确认 bash 命令 | `tool_execution.py::_handle_ask` |
| `ContextCompacted(before_ratio, after_ratio, summarized_messages)` | 历史被确定性压缩（无 LLM 参与） | `agent.py` |
| `TurnStarted()` / `TurnEnded()` | turn 生命周期边界：启动/关闭 Live 区、收尾提交未闭合段落 | REPL `_work_loop` / one-shot `run_once` |

`Wire` 的消费模型：

- **同步消费**（one-shot / 测试 / **REPL**）：设了 `sink` 就在 `send()` 里立刻 `drain()`
  并回调，队列永远是空的，**相邻 delta 从不合并**——每个 `TextDelta` 单独成批（通常
  只有一个元素）。
- **异步消费**（`notify`）：`send()` 只入队并触发 notify，消费端自己 `drain()`。只有
  这个模式能走到"队尾仍是 `TextDelta` 就原地拼接"的合并逻辑。当前正式代码里没有任何
  前端设 `notify`，所以合并逻辑实际是死代码，只由
  `tests/test_fullscreen_interactive.py::test_wire_merges_adjacent_text_deltas_in_queue`
  覆盖。
- **REPL 的 sink 是 `_worker_sink`**：它只把批投进 `queue.Queue`，并用
  `call_from_thread` 唤醒 UI。**防抖发生在 UI 侧，不在 wire 里**：`_wake_pending`
  保证同一时间只有一个唤醒在途，worker 可以继续入队；`_drain_events` 一次排空所有
  待处理批，按批顺序交给 `TranscriptSink`。
- 两者都没设时事件落空（fire-and-forget），loop 对"有没有人在听"无感知。

trace（`AgentResult.trace`）仍由 `run_agent` 维护，是结果对象的一部分，不属于事件流。
`emit()` 同时写 trace 和 `Line`；`ContextCompacted` 写 `event.describe()`；流式正文、
thinking、工具事件都不进 trace。

## 2. 每种输出各自的旅程

| 输出 | 事件 | 进 trace? | 一次性模式 | REPL（Textual） |
|---|---|---|---|---|
| 流式回答文本 | `TextDelta`（原文） | 否（final 行是） | 原样 `print(end="")` | `BlockLog` 末尾活跃 `TextBlock` 原地流式渲染 markdown → 段落闭合后封口定稿并写入 transcript |
| 扩展思考 | `ThinkingDelta`（原文） | 否 | **不打印**（只有 transcript 边车会记录） | 折叠的 `ThinkingBlock`，标题 `✻ Thought for …` |
| `tool_call: ...` | `ToolCallStarted` | 否 | `tool_call: name args` | Live 区 spinner 上的活动工具名（并行时 `name (+N more)`） |
| 工具完成 | `ToolCallCompleted` | 否 | `✓ name`（可带 `(error)` / `(declined)`） | 折叠的 `ToolCallBlock`，标题 `✓ name · 摘要`；状态决定标题颜色 |
| 工具返回内容 | （无事件） | 否 | 否（只经 tool_result 给模型） | 展开 `ToolCallBlock` 的 `result:` 段 |
| diff 预览 | `DiffPreview` | 否 | 完整 diff（`render_diff` 着色） | Live 区 `⏸ diff … waiting for approval` 一行 + 请求里的完整 diff；完整 diff 也可展开对应 `file_edit` 工具块（来自 `args_full`） |
| 命令确认预览 | `CommandPreview` | 否 | 完整 `Command: ...` | Live 区 `⏸ bash … waiting for approval`（命令截断到 60 字符）一行 + 请求里的完整命令；完整命令也可在展开的 `bash` 工具块里 |
| PostToolUse hook | `Line(markup=True)` | 是 | 是 | 是（`TextBlock`，Rich markup） |
| PreToolUse 拦截 | 构造 error block，无 `Line` | 否 | 否（进 tool_result） | 否（进 tool_result；工具块状态为 error） |
| Stop hook 强制续写 | `Line`（continue:） | 是 | 是 | 是 |
| `continue:` / `interrupted` / `final:` | `Line` | 是 | 是 | 是 |
| `ContextCompacted` | `ContextCompacted` | 是（`describe()`） | dim 行 | dim `TextBlock` |
| plan 拒绝 | `Line` | 否 | 是 | 是 |
| ask_user_question 选择 | （无事件，回填 tool_result） | 否 | typer 提示 | 预览进 Live 区、问题进 `QuestionLine`、选项进 `OptionList`；回答提交为 `? question → answer` |
| slash 结果（REPL） | 不走 wire，就地渲染 | 否 | 是（one-shot 的 slash 分支直接 `console.print`） | 是（`_route_slash_command` 直接 `_commit_chunk`） |
| 用户输入回显 | `PromptEcho`（cron）/ 直接 `render_user_prompt`（用户提交） | 否 | `> text` | 整行满宽高亮条：bold `PALETTE.fg` 字 + `PALETTE.echo` 背景，按内容宽度 pad |

## 3. 两个前端

### 一次性模式（`cli.py::run_once` / `_ConsoleWireSink`）

`run_once` 先 `render_header` 打印 banner，再构造
`_console_wire(session.append_transcript if session else None)`。`Wire` 的 sink 是
`_ConsoleWireSink.send`，与 `run_agent` 同线程，每次 `send()` 立刻收到一个事件批：

- 若挂了 `on_transcript`，同一批事件先喂给一个 `TranscriptSink`，把结构化的
  `OutputChunk` / `ThinkingItem` / `ToolCallItem` 写进会话 transcript 边车——one-shot
  因此和 REPL 共享同一份可 resume 的结构化记录。
- `TextDelta` → `console.print(text, end="")`（终端软折行）。
- `Line` → 按 `markup` 开关渲染。
- `PromptEcho` → `> text`。
- `ToolCallStarted` → `tool_call: name args_preview`。
- `ToolCallCompleted` → `✓ name`，带 `outcome` 或 `is_error` 后缀。
- `DiffPreview` → 完整 diff；`CommandPreview` → 完整命令。
- `ContextCompacted` → `[dim]…[/dim]`。
- `ThinkingDelta`、`TurnStarted`、`TurnEnded` 在打印循环里没有分支，不会直接输出；
  one-shot 没有 Live 区，turn 事件只是先经过 `TranscriptSink`，让 transcript 边车在
  `TurnEnded` 时 flush 未闭合段落（如果启用了 transcript）。

`run_once` 在 `run_agent` 前发 `TurnStarted()`，`finally` 里发 `TurnEnded()`；有 session
时还手动把 `render_user_prompt(prompt)` 写进 transcript，保证 one-shot 的 resume 历史
也有 prompt 回显。

### REPL 模式（`ui/app.py::AgentApp`）

**输入层**：`PromptInput` 是 Textual `TextArea`，`multiline` 语义由自定义 `_on_key`
实现：Enter 提交；Ctrl+J、Alt+Enter、Shift+Enter 插入换行（Shift+Enter 依赖终端把
shift 修饰符发出来，不支持的终端用 Ctrl+J / Alt+Enter）；上下键在首行/末行时做历史
回滚（保留未提交草稿）。粘贴超过阈值时 `PasteCache` 把内容换成
`[Pasted text #N +K lines]` 占位符，提交时再展开。补全菜单是独立的 `OptionList`：
slash 命令和 `@file` mention 共用 `CompletionSource`；Enter 接受高亮项（除非输入已经
等于该项，此时 Enter 直接提交），Tab 接受，上下移动，Esc 关闭。输入框边框颜色跟随
permission mode；焦点在输入框时显示终端硬件光标，供 macOS 输入法锚定候选窗。

**worker → UI 线程**：`_work_loop` 从 `_job_queue` 取输入，给每个 turn 建专属 `Wire`
（sink = `_worker_sink`），先 `_worker_sink([TurnStarted()])`，再跑 `run_turn`；异常转成
`Line(markup=False)`（traceback 里的 `[int]` 等片段不能被 Rich markup 吞掉）；`finally`
发 `TurnEnded()`。`_worker_sink` 只做两件事：

1. `_event_queue.put(batch)`；
2. 用 `_wake_lock` / `_wake_pending` 保证同一时间只有一个
   `call_from_thread(_drain_events)` 在途。`call_from_thread` 会阻塞到回调执行，逐 token
   唤醒会把流式变成同步往返；合并唤醒让 worker 继续入队，一次 drain 消费所有已到批。

`_drain_events` 在 UI 线程运行：先把 `_wake_pending` 复位（drain 期间新到的事件会安排
下一次唤醒，不会丢），再一次取空 `_event_queue`，按批调用
`TranscriptSink.handle_batch`，把返回的 render item 逐个 `_append_item`，最后
`_refresh_live()` + `_sync_status()`。spinner 由 `_tick` 每 0.12s 推进一帧，只在 turn
活跃时重绘。

**`TranscriptSink`（`ui/transcript.py`）**：纯状态机，把一批事件折成有序的
`TranscriptItem`（`OutputChunk` / `ThinkingItem` / `ToolCallItem`），不碰任何终端 IO。
排序规则是重点：

- `ThinkingDelta`：若当前没有 thinking 块，先 `_flush_prose()`，让思考落在它前面的
  正文之后；追加文本并记录首尾时间戳。
- `TextDelta`：先 `_flush_thinking()`；`LiveArea.feed_stream()` 按空行切段，**已闭合的
  段落**立即变成 `OutputChunk(format="markdown")`；未闭合段落和半行留在 `LiveArea` 缓冲中，
  由 `BlockLog.update_streaming_text()` 在 `BlockLog` 末尾的活跃 `TextBlock` 中原地流式刷新。
- `ToolCallStarted`：flush thinking + prose；把 `(name, args_preview, args_full)` 记进
  `active_tools`，更新 Live 区的活动工具名；本事件不产生 commit item。
- `ToolCallCompleted`：flush thinking + prose；从 `active_tools` 取出参数，生成
  `ToolCallItem(status=tool_outcome(event), result=event.result)`。每个
  `ToolCallStarted` 都恰好配一个 `ToolCallCompleted`（拒绝、hook 拦截、preflight 失败
  也走 `_finish`）；同批因 `exit_plan_mode` 被跳过的调用没有 Started，但也会收到一个
  `outcome="skipped"` 的 Completed，所以 Live 区不会卡在 running。
- `TurnStarted`：flush（`close_fence=True`），置 `turn_active=True`、记录
  `turn_started_at`、清空流式状态和活动工具。
- `TurnEnded`：flush thinking + prose（`trailing_blank=False`、`close_fence=True`），
  置 `turn_active=False`，清空 preview 和活动工具。
- `DiffPreview` / `CommandPreview`：flush 后写入 `live.pending_preview`（一行
  `⏸ … waiting for approval`），**不提交**；`event_to_chunks()` 里虽然有完整 diff /
  命令的分支，但 REPL 在 `preview_lines()` 就 `continue` 了，永远走不到——只有 one-shot
  的 `_ConsoleWireSink` 会打印完整内容。随后 `_begin_prompt` 会用请求里的
  `header` + `detail` 覆盖这个字段，所以审批界面上的 `⏸` 行来自请求的 `header`
  （`prompt_ui.py::_approval_header`），不是这条 wire 事件。
- 其余（`Line` / `PromptEcho` / `ContextCompacted` 等）：flush 后交给
  `event_to_chunks()`。

`_flush_prose()` 决定未闭合段落怎么落盘：turn 中途（后面还有工具/通知）补一个尾随空行
（`\n\n`），`TurnEnded` 保留原文结尾（通常单个 `\n`）；`close_fence=False` 的中途 flush
不会重置代码围栏状态，避免后续空行把仍在进行的 fenced block 切断。

**提交与渲染**：`_append_item` 先写 transcript 边车（`on_transcript`），再
`BlockLog.append_item(item)`：

- `OutputChunk` → `TextBlock`：`chunk_to_text(chunk, width=content_width())` 生成 Rich
  `Text`；markdown 在 `content_width()` 处换行；`full_width` 的 prompt 条在这里 pad；
  resize 时对 markdown / full_width 块重新渲染。`BLOCK_GUTTER = 2`，与 CSS 的
  `#log > .text { margin: 0 2 }` 保持一致。
- `ThinkingItem` / `ToolCallItem` → `StepBlock`。**两个 prose chunk 之间连续的 thinking
  和 tool item 合并成一个可折叠 step 组**，标题形如 `✻ 2 thinking, 3 tools`；组内每个
  `ThinkingBlock` / `ToolCallBlock` 也各自可折叠，默认全部收起。step 组在第一个 item
  到达时就 mount，后续 item 原地追加并更新计数；下一个 `TextBlock` 关闭当前组。
  `Ctrl+O` 切换最近一个可折叠块，鼠标点标题也能展开。
- `ThinkingBlock` 标题带模型思考时长（`✻ Thought for 184ms` / `1.2s`），无边框无背景。
- `ToolCallBlock` 标题是 `format_tool_call()` 的单行摘要（`✓ bash · rg -n foo`）；
  展开后显示 pretty JSON 参数、`file_edit` 的着色 diff、以及 `result:` 观察文本；标题
  颜色按 `ok` / `error` / `declined` / `skipped` 区分。
- `BlockLog` 最多保留 `MAX_BLOCKS = 2000` 个顶层 widget，超出后从最旧的开始移除。
  默认自动跟随底部；用户向上滚动时暂停，滚回底部后恢复。文本选择由
  `_SelectableStatic` 按渲染后的视觉行映射；在 log 中选中文本后 `Ctrl+C` 复制
  （输入框内的 `Ctrl+C` 仍是中断/退出），macOS 额外走 `pbcopy`，因为不少终端忽略
  OSC 52。

**Live 区**：`_refresh_live()` 调 `render_live(self._live, width, now)`，内部复用
`LiveArea.formatted()`：

- turn 活跃时第一行是一个空行，然后是 spinner：
  `⠋ thinking · 3s  esc to interrupt`，有活动工具时显示工具名。
- 接着是 `pending_preview`（确认/提问正文，`cap_preview_lines` 截到 20 行）；所有行用
  `cell_len` 按显示宽度裁剪，CJK 宽字符不会把 Live 区撑出额外行。
- 流式正文不在 `LivePanel` 展示，而是直接在 `BlockLog` 末尾的活跃 `TextBlock` 中原地更新。

**状态栏**：`StatusBar` 显示 permission mode 徽标、cwd、git 分支（脏标记）、上下文
占用条、右对齐的 `provider/model`。git 探测有 2s TTL，避免每个流式批都起子进程。

**批准/提问**：worker 的 `state.asker` 指向 `_terminal_asker`；它
`call_from_thread(_begin_prompt)` 后在 `queue.Queue` 上阻塞等待。`_begin_prompt`：

1. 把请求正文（`render_prompt_request`：`⏸ … waiting for approval` header + diff /
   命令 / plan 面板）放进 `LiveArea.pending_preview`，并临时关闭 `turn_active`，避免
   spinner 和预览抢空间；
2. 把问题标题放进 `QuestionLine`（`prompt_for_request`）；
3. 把选项放进 `OptionList`（confirm: `y/n/a`；choice: 数字 + `0` skip）；
4. 按键处理：上下/j/k 移动，Enter 确认，`y/n/a` 直接选，choice 支持数字，Esc/0 skip。

`_resolve_prompt` 把答案放回 worker 的队列；`_finish_prompt` 恢复 `turn_active`、清空
preview、把回答提交成 `? question → answer` 的 `OutputChunk`。confirm 选 `a` 时还会把
permission mode 切到 `acceptEdits`。**提问期间不写 stdout**：Textual 的输入焦点和
渲染都由 app 管理，任何绕过 widget 的终端写入都可能和输入处理竞争。

**slash 与 cron**：`_route_slash_command` 直接 `dispatch_slash`，结果用
`_commit_chunk` 就地提交，不走 wire、不进 trace；`should_query` 时回显 prompt 并把
展开后的 prompt 放进 `_job_queue`；`should_exit` 时 `app.exit()`。cron 到点的 prompt
在 worker 线程里直接 `_worker_sink([PromptEcho(...)])` / `[Line(...)]`，复用同一条
投递路径。

**resume**：`run_interactive_shell(initial_transcript=session.transcript_items)` 把
结构化的文本/thinking/tool item 交给 app；`on_mount` 用
`call_after_refresh(_commit_initial_chunks)` 在首次布局后重放（此时 log 才有真实宽度，
不会按 80 列硬折行），且**只画不写**——这些 item 已经在 transcript 文件里，不能再
append 一次。transcript 边车按 `kind` 存 `text` / `thinking` / `tool`，旧的无 `kind`
记录按文本块读取；`full_width` 只存意图，resume 时按当前终端宽度重新 pad。

## 4. 关键设计约束（踩坑提醒）

1. **流式半行只在 Live 区攒**——`LiveArea.stream_pending` 持有未完成半行；delta 驱动的
   提交只发生在空行闭合段落时（`feed_stream()` 返回非空列表）。未闭合段落与半行由
   `_flush_prose()` 收走：`TurnEnded`（`trailing_blank=False`、`close_fence=True`），
   以及 turn 中途任何非 delta 事件之前（`ToolCallStarted` / `Line` / 预览等，补一个
   尾随空行、`close_fence=False`）——**不是只有 TurnEnded 才 flush**。
2. **工具层不发字符串行**——`tool_execution.py` 只发
   `ToolCallStarted/ToolCallCompleted/DiffPreview/CommandPreview`；要改显示格式去
   `ui/events.py`（`format_tool_call` / `format_tool_fold` / `event_to_chunks`）、
   `ui/live.py::preview_lines` 或 `ui/blocks.py`（折叠块），不要改工具层。
3. **提交绝不能写 stdout / `print_formatted_text`**——Textual 接管屏幕和输入，已提交
   内容必须 mount 成 `BlockLog` 的 widget，进行中内容只更新 `LivePanel`。任何绕过
   widget 的终端写入都会和 Textual 的渲染/输入竞争，表现为画面错位或后续输入失效。
4. **thinking 必须先于它后面的正文落盘**——`TranscriptSink` 在收到 `TextDelta` 或
   `ToolCallStarted` 时先 `_flush_thinking()`；否则思考块会跑到它本应解释的答案后面。
   同理，prose 必须在工具调用前 `_flush_prose()`，否则工具行会出现在自己的前言行上面。
5. **`ToolCallStarted` / `ToolCallCompleted` 必须成对**——每个 Started 都恰好有一个
   Completed，包括 denied、hook 拦截、preflight 失败、用户拒绝（`declined`）；同批
   被 skip 的调用没有 Started，但也会发一个 `outcome="skipped"` 的 Completed。Live
   区的活动工具名和折叠块都依赖这个配对。
6. **`tool_result` 必须按 `tool_use` 顺序返回**——并行只读组靠
   `ThreadPoolExecutor.map` 保序，这是回填模型的协议约束，与显示无关但改动时最易破坏。
7. **`Wire.send` 线程安全，但 sink/notify 在调用方线程运行**——REPL 的
   `_worker_sink` 只做 `queue.put` + `call_from_thread`，不做任何 UI 操作；
   `call_from_thread` 会阻塞，所以用 `_wake_pending` 合并唤醒，不能逐事件调用。
8. **slash 结果绕过 wire**——它不经事件流、不进 trace；若要 slash 输出也进事件流，
   需在 `_route_slash_command` / `_handle_cron_prompt` 显式处理。
9. **resume 的 transcript 边车是结构化的**——`kind=text/thinking/tool`；文本块保留
   `fragments` 和 `full_width` 意图，不存 pad 后的行。`_commit_initial_chunks` 只画不
   追加。`Session.load_latest` 的 `_is_session_file()` 排除了
   `<id>.transcript.jsonl`，所以 `-c` / `--continue` 不会再加载到 transcript 文件。
10. **`full_width` 只在渲染时 pad**——`pad_full_width()` 按视觉行累计 `cell_len`、tab
    先 `expandtabs(8)`，padding 继承该行最后一个非空样式；超宽行不 pad，交给渲染端软
    折行。存储层保持未 pad，否则 transcript 会把某个终端宽度写死。片段的样式直接使用
    Rich 内联词汇（`bold #c9d1dc on #2c3542`），`chunk_to_text()` 把它们交给
    `rich.text.Text`，不再有 pt → Rich 的翻译层。
11. **`BlockLog.content_width()` 与 CSS gutter 必须同步**——`BLOCK_GUTTER = 2` 和
    `#log > .text { margin: 0 2 }` 是同一个值；只改一边会让 markdown 换行宽度和实际
    可用宽度错位，prompt 高亮条也会短一截或溢出。
12. **多行输入的键位**——Enter 提交、Ctrl+J / Alt+Enter / Shift+Enter 换行；上下键在
    首行/末行才做历史回滚。`TEXTUAL_DISABLE_KITTY_KEY=1` 是中文/日文输入能用的前提
    （kitty 协议的超长 key report 会被 Textual 丢弃）；焦点在输入框时用
    `set_terminal_cursor(True)` 显示硬件光标，macOS 输入法才会把候选窗锚到光标处。
13. **gap 只由 Live 提供**——prompt echo 以单个 `\n` 结尾，`LiveArea.formatted()` 在
    turn 活跃时先补一个 `\n`。两边都加会变成两个空行；Live 不在 turn 活跃时输出这行，
    所以空闲时 `LivePanel` 高度为 0。
14. **`SlashResult.message` 必须是文本**——REPL 的 `_route_slash_command` 把它塞进
    `OutputChunk`，cron 路径则 `_worker_sink([Line(str(result.message))])`；返回 Rich
    renderable（如 `Table`）会被 `str()` 成 `<rich.table.Table object at 0x...>`。
    `/sessions` 由 `session._sessions_text()` 用离屏 `Console(record=True).export_text()`
    转成文本表格；新增 slash command 需要表格时照此办理。
15. **Live 区必须有界**——`pending_preview` 最多 20 行，且按
    `cell_len` 裁剪；否则长 diff / plan 会把输入框顶出屏幕。确认/提问正文走
    `cap_preview_lines()`。
16. **BlockLog 的自动滚动与裁剪**——用户向上滚动后暂停跟随，滚回底部恢复；超过
    `MAX_BLOCKS` 时从最旧的顶层 widget 开始移除（正在收集的 `StepBlock` 或流式 `TextBlock`
    被移除时要清空 `_current_step` / `_streaming_text`）。

## 5. 调试速查表

| 想找的输出 | 事件 | 进 trace? | 终端可见? |
|---|---|---|---|
| 流式回答文本 | `TextDelta` | 否（final 行是） | 是（`BlockLog` 末尾 `TextBlock` 原地流式 → 定稿） |
| 扩展思考 | `ThinkingDelta` | 否 | 是（折叠 `ThinkingBlock`；one-shot 不打印） |
| `tool_call: ...` | `ToolCallStarted` | 否 | 是（Live 活动工具名） |
| 工具完成 | `ToolCallCompleted` | 否 | 是（折叠 `ToolCallBlock`） |
| 工具返回内容 | （无） | 否 | 是（展开工具块） |
| diff / 命令确认 | `DiffPreview` / `CommandPreview` | 否 | 是（Live `⏸ … waiting for approval` 一行 + 请求里的完整内容；完整内容也在展开的工具块或 one-shot） |
| PostToolUse hook | `Line(markup=True)` | 是 | 是 |
| Stop hook 强制续写 | `Line`（continue:） | 是 | 是 |
| compacted 提示 | `ContextCompacted` | 是 | 是（dim 行） |
| slash 结果（REPL） | （不走 wire） | 否 | 是 |
| interrupted | `Line` | 是 | 是 |
| 文本块顺序错乱 | — | — | 检查 `TranscriptSink` 是否在工具/正文前 flush（约束 4） |
| Live 区卡在 running | — | — | 检查 Started/Completed 是否配对（约束 5） |
| 输入后无反应 | — | — | 检查是否绕过 widget 写了 stdout，或输入法/kitty 编码问题（约束 3、12） |
| 提交的 prompt 没有整行背景 | — | — | 检查 `full_width=True`、`content_width()` 与 `BLOCK_GUTTER`（约束 10、11） |
| spinner 与 prompt 的空行不对 | — | — | 空行只由 `LiveArea.formatted()` 的前导 `\n` 提供（约束 13） |
| 折叠块顺序不对 | — | — | 检查 `StepBlock` 是否在 prose 到达时被关闭 |
| resume 后历史重复 | — | — | `_commit_initial_chunks` 只能画，不能 `_append_item`（约束 9） |
| `-c` 回放为空 / `KeyError: 'role'` | — | — | 确认 `_is_session_file()` 仍在过滤 `<id>.transcript.jsonl`（约束 9） |
| 提问期间输入无反应 | — | — | 检查 `_begin_prompt` / `_finish_prompt` 是否正确恢复 `turn_active` 和焦点 |
