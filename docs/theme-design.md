# 主题与样式收敛设计

本文档描述如何把 agent-code 的主题系统收敛为**单一入口**，并让待渲染数据只携带
**语义角色**、不再硬编码 Rich 内联样式。它是 `docs/output-pipeline.md` 的补充：
后者讲 wire 事件如何从前端解耦，本文讲「颜色/样式决策」如何从前端数据中解耦。

> 状态：已实施（Phase 0/1/2 + 护栏测试）。开发阶段不考虑向后兼容，因此
> `format="rich"` 与 `OutputChunk.fragments` 已彻底删除，没有只读回退路径。
>
> 实施备注（与上文设计的差异）：
> - 保留 `OutputChunk.format` 字段（未改名 `content`），取值收敛为 `plain`/`markdown`。
> - `OutputChunk.fragments`、`rich_markup_fragments`、`Line.markup`、`SlashResult.markup`
>   均已删除；数据只携带 `spans`/纯文本。
> - `SlashResult` 通过 `spans` 携带样式，控制台与 TUI 在渲染边界解析。
> - 旧 transcript（含 `fragments`/`format=rich`）不再兼容；开发阶段可清空 `.agent/sessions`。
>
> 文中 `file:line` 为设计时的代码位置。

---

## 1. 背景、目标与非目标

### 背景

- 颜色真值已集中在 `agent_code/palette.py`，但样式应用分成两套：
  - Textual `Theme` + `styles/default.tcss` 变量；
  - 散落在 Python 里的 `f"bold {PALETTE.x}"` 内联样式串。
- `OutputChunk.fragments` 把 Rich style 字符串直接存进 wire 数据，`format="rich"`
  让数据与 Rich markup 绑定（`agent_code/output.py:87-94`、`agent_code/session.py:62-99`）。
- 结果是「角色 → 样式」的决策分散在多个模块，换主题要同时改 CSS 变量映射和一堆内联串。

### 目标

1. **单一入口**：改主题只改一个地方（一个 `Theme` / `TOKENS` 定义），Textual Theme、
   tcss 变量、Rich 内联样式、Markdown/语法高亮全部由它派生。
2. **数据无样式**：wire 数据（`OutputChunk` / `Line` / `SlashResult`）只带语义角色，
   渲染时在边界解析成具体样式。
3. **两端一致**：console 与 TUI 对同一角色得到同一视觉语义，且不互相引入对方 toolkit。

### 非目标

- 本文不追求「后端完全不 import rich」。那是把渲染从 `output.py` 拆出去的独立问题
  （见 §9），本设计与之兼容但不包含。
- 不改变 TUI 的交互/布局行为，只改样式来源与数据形状。

---

## 2. 现状问题（精确到文件）

| 问题 | 位置 | 说明 |
|---|---|---|
| 内联样式散落 | `ui/banner.py:21-34`、`ui/render.py:16-35`、`ui/blocks.py:112-182`、`ui/events.py:150`、`ui/prompts.py:59-94`、`ui/completion.py:24` | 同一语义在多个模块重复构造样式串 |
| 数据携带样式 | `output.py:87-94`（`fragments`）、`wire.py` 的 `Line.markup`、`slash.py:199-209`（`markup=True`） | wire 层认识 Rich 方言与具体颜色 |
| 样式在扁平化时被固化 | `output.py:132-148`（`_style_to_inline_str`） | `Style` 被压成含 hex 的字符串，语义丢失 |
| 主题两处表达 | `palette.py` + `ui/theme.py` | 颜色值来自同一处，但「角色→样式」没有单一归属 |
| CSS 与 Content 双写标题色 | `ui/styles/default.tcss:201-212` 与 `ui/blocks.py:123-153` | `.tool.ok` 用 `$success`，`_style_tool_label` 又用 `PALETTE.success`，权威不明确 |

结论：不是「颜色值分散」（已收在 palette），而是「**角色 → 样式**的映射分散」。

---

## 3. 设计原则

1. **数据描述「是什么」，渲染器决定「长什么样」。** 数据里出现 `role="tool.ok"`，
   绝不出现 `bold #7ee787`。
2. **单一真值源**：`Palette`（hex 值）+ `TOKENS`（角色→属性）共同构成 `Theme`，
   是唯一入口。
3. **保持叶子约束**：共享 `theme` 模块不得 import Textual（保持 console 路径不拉
   Textual，延续 `tests/test_output_render.py:52` 的约束）。Textual Theme 的构造放在
   `ui/theme.py`，作为 `Theme` 的下游适配器。
4. **语义 token 优于样式名**：用 `tool.ok` 而不是 `agent.tool.ok` 这种 Rich 命名样式，
   避免数据层认识 Rich。
5. **可回放**：transcript/session JSONL 用稳定的 `spans` 序列化；开发阶段不做旧字段兼容。

---

## 4. 目标架构

### 4.1 分层

```
                      ┌──────────────────────────────┐
   palette hex ─────▶ │  agent_code/theme.py (leaf)   │
                      │  Palette · StyleToken · TOKENS│
                      │  Theme.rich_style()/rich_theme│
                      └──────────┬───────────────────┘
                                 │ (禁止 import textual)
        ┌────────────────────────┼──────────────────────────┐
        ▼                        ▼                          ▼
  wire/output 数据          console 适配器              ui/theme.py 适配器
  Span(role)                cli.py 渲染                  Textual Theme + tcss 变量
  OutputChunk.spans         role→rich_style              role→rich_style(Content)
```

- **共享叶子** `agent_code/theme.py`：颜色真值 + 角色表 + Rich 样式解析。可 import
  `rich`，**禁止 import `textual`**。
- **数据层** `output.py` / `wire.py` / `session.py`：只引用 `Span(role)`，不算样式。
- **console 前端** `cli.py`：`Span.role → THEME.rich_style(role)`。
- **TUI 前端** `ui/*`：Static 内容同样 `THEME.rich_style(role)`；widget chrome 通过
  `ui/theme.py` 生成 Textual `Theme`，tcss 只引用变量。

### 4.2 单一入口：`Theme` 与 `TOKENS`

```python
# agent_code/theme.py（叶子，禁止 import textual）
from typing import Literal

PaletteSlot = Literal[
    "fg", "muted", "faint", "accent", "accent_alt", "success",
    "warning", "error", "info", "on_accent", "bg", "surface",
    "panel", "line", "line_strong", "selection", "echo",
]


@dataclass(frozen=True)
class StyleToken:
    fg: PaletteSlot | None = None
    bg: PaletteSlot | None = None
    bold: bool = False
    italic: bool = False
    underline: bool = False
    dim: bool = False


TOKENS: dict[str, StyleToken] = {
    # 通用
    "accent":            StyleToken(fg="accent", bold=True),
    "muted":             StyleToken(fg="muted"),
    "faint":             StyleToken(fg="faint"),
    # 状态栏
    "status.mode.default": StyleToken(fg="on_accent", bg="accent", bold=True),
    "status.mode.plan":    StyleToken(fg="on_accent", bg="warning", bold=True),
    "status.seg.ctx":      StyleToken(fg="info"),
    "status.ctx.hot":      StyleToken(fg="warning", bold=True),
    # live
    "live.spinner":      StyleToken(fg="accent", bold=True),
    "live.preview":      StyleToken(fg="warning"),
    "live.steer":        StyleToken(fg="accent_alt", bold=True),
    "live.queued":       StyleToken(fg="muted"),
    # diff
    "diff.add":          StyleToken(fg="success"),
    "diff.remove":       StyleToken(fg="error"),
    "diff.hunk":         StyleToken(fg="accent"),
    # 工具块
    "tool.mark.ok":      StyleToken(fg="success", bold=True),
    "tool.mark.error":   StyleToken(fg="error", bold=True),
    "tool.name":         StyleToken(fg="fg", bold=True),
    "tool.summary":      StyleToken(fg="info"),
    "step.mark":         StyleToken(fg="accent_alt", bold=True),
    # prompt
    "prompt.echo":       StyleToken(fg="fg", bg="echo", bold=True),
    "prompt.answer.ok":  StyleToken(fg="success", bold=True),
    # markdown（供 Markdown / Pygments 主题生成）
    "md.h1":             StyleToken(fg="accent", bold=True),
    "md.code":           StyleToken(fg="accent", bold=True),
    # ... 其余按现有语义补齐
}


@dataclass(frozen=True)
class Theme:
    palette: Palette = Palette()
    tokens: Mapping[str, StyleToken] = field(default_factory=lambda: TOKENS)

    def rich_style(self, role: str) -> str:
        token = self.tokens[role]  # 未知角色直接 KeyError，便于测试发现漏配
        parts: list[str] = []
        if token.bold:
            parts.append("bold")
        if token.italic:
            parts.append("italic")
        if token.underline:
            parts.append("underline")
        if token.dim:
            parts.append("dim")
        if token.fg:
            parts.append(getattr(self.palette, token.fg))
        if token.bg:
            parts.append(f"on {getattr(self.palette, token.bg)}")
        return " ".join(parts)

    def css_variables(self) -> dict[str, str]:
        """导出 Textual 标准槽位之外的 CSS 变量。"""
        ...

    def rich_theme(self) -> RichTheme:
        """可选：把角色暴露为 Rich 命名样式，供需要命名样式的场景使用。"""
        return RichTheme({f"agent.{role}": self.rich_style(role) for role in self.tokens})


THEME = Theme()
```

要点：

- **角色表是唯一「语义 → 样式」决策点**。新增一种强调色/加粗，只改这里。
- `rich_style` 加 `functools.lru_cache`（`Theme` 不可变），避免每次渲染重新拼串。
- 未知角色抛 `KeyError`；配合测试遍历代码中出现的所有 role，保证无漏配。
- `TOKENS` 的 `fg`/`bg` 只引用 `PaletteSlot`，**没有任何 hex 字面量**；hex 只在 `Palette`。

### 4.3 数据模型：`Span` 取代 `fragments`

```python
# agent_code/output.py
@dataclass(frozen=True)
class Span:
    text: str
    role: str = ""  # 语义 key；空串表示默认前景


@dataclass(frozen=True)
class OutputChunk:
    text: str
    spans: tuple[Span, ...] = ()                        # 取代 fragments
    content: Literal["text", "markdown"] = "text"        # 语义内容类型，取代 format
    full_width: bool = False                            # 布局意图，前端解释
```

- `format="rich"` 被 `spans` 取代（Rich markup 变成显式 `Span`）。
- `format` 收敛为 `content ∈ {text, markdown}`——这是**内容类型**，不是样式方言。
- `full_width` 保留（布局意图，前端各自解释，与当前语义一致）。

`wire.py`：

```python
@dataclass(frozen=True)
class Line:
    text: str
    role: str = ""  # 取代 markup: bool
```

对需要混排的 `Line`（如 `Diff for path:`），改为携带 `spans` 或拆成多个
`OutputChunk`；后台不再拼 `[dim]...[/dim]`（`ui/app.py:427`、`ui/events.py:140` 等
全部改为 `Span`/角色）。

### 4.4 解析流程

**console 适配器（`cli.py`）**

```python
def span_text(chunk: OutputChunk) -> Text:
    text = Text()
    for span in chunk.spans:
        text.append(span.text, style=THEME.rich_style(span.role) if span.role else "")
    return text
```

若 chunk 无 spans 且 `content == "markdown"`，走 Markdown 渲染器（§4.5）。

**TUI 适配器（`ui/render.py::chunk_to_text`）**

- 逻辑同上；`full_width` 仍走 `pad_full_width`。
- `Static` 拿到的是已解析好的 `Text`，行为与现在完全一致。Textual 8.2.x 会把
  `Text` 经 `Content.from_rich_text(..., console=app.console)` 转成内部
  `Content`（见 `textual/visual.py:103`），因此只要在边界解析成具体样式即可，无需
  依赖 Textual 内部样式表。

**TUI chrome（`ui/theme.py` + tcss）**

```python
# ui/theme.py
AGENT_THEME = TextualTheme(
    name=THEME_NAME,
    primary=THEME.palette.accent,
    ...
    variables=THEME.css_variables(),  # 来自共享 Theme
)
```

tcss 继续写 `$accent` / `$panel` 等，但这些变量由 `THEME.css_variables()` 注入，
**上游仍只有一个入口**。

**Content 标题颜色归属**：现在 tcss（`.tool.ok > CollapsibleTitle`）和
`_style_tool_label` 同时决定颜色。新设计下**以 `Span` / `Content` 为准**，删除 tcss
里的标题颜色规则，只保留布局规则，消除双写。

### 4.5 Markdown 与语法高亮

- `_MARKDOWN_THEME`、`_AgentSyntaxStyle`、`_PYGMENTS_COLOR_MAP` 全部由 `THEME`
  派生（角色 `md.*` + palette），不再直接写 `PALETTE.x`。
- 具体做法：Pygments token → 映射到 `md.*` 角色 → `THEME.rich_style`。当 Pygments
  升级引入新颜色时，现有测试 `tests/test_output_render.py:67` 会先失败。
- Markdown 仍由 Rich 渲染（跨前端复用）：它是「内容 → 富文本」的通用步骤，不属于
  TUI 专有；其产出在边界转成 `Span` / `Style`。

---

## 5. 备选方案与被否原因

| 方案 | 说明 | 结论 |
|---|---|---|
| A. 全部改用 Textual `Markdown` widget + CSS class | TUI 完全 CSS 化 | 否：console 前端没有 Textual，会分叉两套渲染；`Content` span 不能引用 widget CSS class |
| B. 数据里放 Rich 命名样式 `"agent.accent"`，靠 `app.console.push_theme` 解析 | 最少改动 | 半否：可行，但数据仍认识 Rich 命名空间，不如 role 干净；可作为过渡 |
| C. 数据放 role，边界解析（本文） | 数据与表现彻底解耦 | **采用** |

方案 B 可作为 Phase 1 的简化变体，但最终仍建议落到 role。

---

## 6. transcript / session JSONL schema

开发阶段不考虑向后兼容：序列化直接从旧 schema 切换到新 schema，没有回退读取。

**新 schema**

```jsonc
{"kind":"text","text":"...","format":"plain","spans":[["tool.ok","✓"],[""," bash"]],"full_width":true}
```

- 只写 `spans`；`fragments` 字段已从模型和序列化中删除。
- `format` 取值收敛为 `plain` / `markdown`；`rich` 不再是合法值。
- 旧 transcript 文件（含 `fragments` 或 `format=rich`）不再兼容；开发阶段可直接
  清空 `.agent/sessions`。

---

## 7. 迁移计划（文件级）

### Phase 0 — 单一入口（不改数据，行为不变）

- 新增 `agent_code/theme.py`：`Palette`（从 `palette.py` 迁入）、`StyleToken`、
  `TOKENS`、`Theme`、`THEME`。
- `agent_code/palette.py` 保留为兼容 re-export（测试/旧 import 不破）。
- `ui/theme.py` 改为：从共享 `THEME` 生成 `AGENT_THEME`；`PALETTE` / `Palette`
  re-export 保持。
- 把以下内联样式改为 `THEME.rich_style(role)`：
  - `ui/banner.py:21-34`
  - `ui/render.py:16-35`（`_STATUS_COLORS` 可直接变成「token 即 role」）
  - `ui/blocks.py:112-182,219-283`
  - `ui/events.py:150`
  - `ui/prompts.py:59-94`
  - `ui/completion.py:24`
  - `slash.py:96-106`
- 删除 tcss 中与 `Content` 重复的标题颜色规则（`.tool.ok/error/...`），保留布局。
- **验收**：`just check` 通过；视觉无变化；新增测试「代码中除 theme.py 外无 hex 字面量」。

### Phase 1 — 数据语义化（引入 Span，保留 fragments）

- `output.py`：新增 `Span`；`OutputChunk` 增加 `spans` 与 `content`，保留
  `fragments`（deprecated）。
- `chunk_fragments` 改为：有 `spans` 时解析为片段；否则处理 `fragments` / markdown
  旧路径。
- 构造函数改造：`ui/banner.py`、`ui/prompts.py`、`ui/events.py`、`session.py`、
  `ui/transcript.py`、`ui/blocks.py`。
- `slash.py`：`/help`、`/sessions` 返回带 `spans` 的 `OutputChunk`（或让
  `SlashResult` 携带 chunks），移除 `PALETTE` 与 `markup=True`。
- `session.py`：写入 `spans`；读取优先 `spans`，回退 `fragments`。
- **验收**：新增/旧 transcript 回放均正常；`test_output_render` 更新为检查 `spans`
  角色而非 hex。

### Phase 2 — 去 Rich 方言

- 移除 `format="rich"` 分支：`ui/events.py:126,133-140`、`ui/app.py:427,451,517`、
  `slash.py:188,198,209`。
- `wire.Line.markup` → `Line.role` / `spans`；`tool_execution.py:331`、
  `agent.py:139` 改造。
- Markdown 主题由 `THEME` 派生，删除 `output.py` 中 `PALETTE` 直用。
- 删除 `OutputChunk.fragments`（弃用期结束）。
- **验收**：`rg "PALETTE"` 只出现在 `theme.py`（及兼容 re-export）。

### Phase 3 — 护栏

- 扩展 `tests/test_output_render.py:52`：
  - `agent_code.output` / `agent_code.theme` 不加载 Textual、不加载 `agent_code.ui`。
  - 遍历 `TOKENS`：所有 `fg` / `bg` 是合法 `PaletteSlot`；`rich_style` 可解析。
  - 扫描源码：除 `theme.py` 外无 `#[0-9a-f]{6}`；除 `theme.py` / 兼容层外无 `PALETTE`。
- 扩展 `tests/test_tui.py:902`（无 hex）到 Python 侧。
- 可选：用 `Literal` 约束 role 常量集合，让 `pyright` / `ty` 参与校验。

---

## 8. 测试与护栏清单

| 测试 | 目的 |
|---|---|
| `test_theme_roles_resolve` | 遍历 `TOKENS`，`rich_style` 均返回合法样式 |
| `test_no_hex_outside_theme` | 防止有人在 Python 里重新硬编码颜色 |
| `test_no_palette_outside_theme` | 防止绕过单一入口 |
| `test_output_layer_no_textual` | 保持 console 路径不拉 Textual（已有，扩展） |
| `test_transcript_v1_v2_roundtrip` | 旧 `fragments` 与新 `spans` 都能回放 |
| `test_unknown_role_fails_fast` | 漏配角色在测试期暴露 |
| `test_markdown_only_uses_theme_colors` | Pygments 升级漏映射时失败（已有，改为角色断言） |

---

## 9. 风险与开放问题

1. **`output.py` 仍同时是数据模型 + 渲染器**：本文只解决样式入口；真正「后端不
   import rich」需要把 Markdown/片段化迁移到前端适配模块（Phase 3+ 的另一条轴）。
   本设计兼容该后续拆分，不阻碍它。
2. **Textual 私有 API**：`_apply_styled_label` 依赖 `block._title.label`
   （`ui/blocks.py:185`）。样式收敛不解决这个脆弱点；建议后续用公开能力或自定义
   title widget，但不在本次范围。
3. **旧 transcript 配色冻结**：旧 `fragments` 无法反推 role，回放保留旧色。需产品
   层面接受。
4. **状态栏「伪 class」**：`ui/status.py` 用 `class:seg.ctx` 只是给 `_STATUS_COLORS`
   做 key 匹配，并非真 CSS。Phase 0 可直接把它改成纯 role 表，去掉误导性的
   `class:` 前缀。
5. **tcss 与 token 的职责边界**：建议约定——**布局/间距/边框/背景用 tcss；文本/图标/
   语义色用 token**。这样既有单一入口，又不强行把布局塞进 Python。
6. **`format="rich"` 过渡期**：已决定不设过渡期。开发阶段直接删除 `rich` 取值与
   `fragments`，不保留只读解析。

---

## 10. 附录：改造前后对比

**用户 prompt echo（现在）**

```python
# ui/events.py:150
style = f"bold {PALETTE.fg} on {PALETTE.echo}"
fragments = ((style, body), ("", "\n"))
return OutputChunk(body + "\n", fragments=fragments, full_width=True)
```

**改造后**

```python
return OutputChunk(
    body + "\n",
    content="text",
    full_width=True,
    spans=(Span(body, "prompt.echo"), Span("\n", "")),
)
```

样式串只在 `TOKENS["prompt.echo"]` 定义一次。

**工具标题（现在）**

```python
# ui/blocks.py:131
mark_style = mark_colors.get(status, f"bold {PALETTE.success}")
```

**改造后**

```python
mark_style = THEME.rich_style(f"tool.mark.{status}")
```

角色缺失会 `KeyError`，并由测试兜底。

**状态栏（现在）**

```python
_STATUS_COLORS = {"mode.plan": f"bold {PALETTE.on_accent} on {PALETTE.warning}", ...}
```

**改造后**

```python
color = THEME.rich_style(token)  # token 即 role：status.mode.plan / status.seg.ctx ...
```

---

## 11. 一句话总结

把「角色 → 样式」从散落的 Python 内联串和双份主题表达，收进**一个叶子 `Theme`
对象**；wire 数据只传 `Span(role)`，console/TUI 在边界统一解析。这样「改主题」=
改 `TOKENS` / `Palette` 一处，数据层也不再硬编码 Rich 样式。
