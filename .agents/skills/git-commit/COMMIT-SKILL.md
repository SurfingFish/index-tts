---
name: git-commit
description: >-
  当用户要求生成 git commit message、提交代码（git commit）、总结暂存区改动时使用此 skill。
  严格按高信噪比规范生成 commit 信息，禁止编造背景与复述 diff 废话。
---

# Git Commit 生成与提交规范

## 执行流程
1. 先获取变更概览与降噪后的 diff（优先检查暂存区 `--cached`；若暂存区为空，则提示用户或检查工作区）：
   - 分支名：`git branch --show-current`
   - 概览：`git diff --cached --stat`
   - 详情（排除锁文件噪音）：`git diff --cached -- . ':(exclude)*lock*' ':(exclude)*.sum'`
2. 按下方规范生成 commit message。
3. 若用户仅要求“生成 commit message”，直接输出裸文本；若用户要求“直接提交”，先展示生成的 message 确认（或按用户明确要求直接执行 `git commit`）。

## 1. 输出格式
- **裸文本输出**：直接输出 commit message 本体，不加 Markdown 代码块，不输出寒暄、解释或“建议拆分 commit”等说教。
- **结构**：
  <type>(<scope>): <subject>
  <空行，有正文时必填>
  <body，按需省略>
  <空行，有 footer 时必填>
  <footer，仅破坏性变更或上下文明确提供 Issue 编号时填写>

## 2. Header 规范
- `type` 仅限：`feat | fix | refactor | perf | docs | test | build | ci | chore | style | revert`（禁止自造 `update`、`modify`、`optimize` 或 `feat/fix`）。
- `scope`：受影响的模块名，跨多模块时可省略。
- `subject`：中文 ≤ 30 字（英文 ≤ 50 字符），末尾不加句号；使用精准动词（新增/修复/移除/限制/缓存/回退/迁移/校验/禁用），禁止单独用模糊动词（更新/修改/调整/优化）。
- 破坏性变更在 `type(scope)` 后加 `!`（如 `feat(api)!: ...`）。

## 3. 分级详略
- **微小改动**（typo、注释、格式化、简单文案、依赖微调）：**仅输出单行 Header**，不写 Body。
- **常规改动**：Header + 空行 + 1~3 条 `- ` 列表，总行数 ≤ 8 行。不要加 `【背景】【变更】` 等多余标题。
- **重大/破坏性改动**：Body 最多 5 条，Footer 用标准格式写 `BREAKING CHANGE: <影响与迁移方式>`。

## 4. 证据门控（严禁编造背景）
- **允许写原因**：仅当 diff 中有明确技术因果（如判空防 NPE、加锁防竞态、修复越界），或用户提供了外部上下文/语义化分支名时，才简述原因。
- **禁止编造**：纯业务规则调整且无外部说明时，**强制省略原因，只写核心行为变化**。
- **同义反复自检**：删掉“为了/由于…”前半句后信息量不变的废话必须删除。

## 5. 信噪比与标识符原则
- **混合改动降噪**：按优先级 `feat/fix > perf/refactor > test/docs > build/ci/chore/style` 决定 `type`，格式化与锁文件噪音忽略或末条半句带过。
- **写行为不抄 Diff**：不列修改文件清单、行号、内部私有函数或临时变量名，不直译代码语法。
- **必须精确点名的例外**：涉及对外契约（公共 API/路由、配置项、环境变量、数据库表/字段、关键依赖版本、错误码）的增删改，用反引号精确点名。

## 6. 禁用的 AI 味废话
- 禁用空话：`提升可读性`、`优化代码结构`、`增强健壮性`、`提高稳定性`、`提升用户体验`、`便于后续维护`、`确保逻辑正确性`。
- 禁用元叙述：`本次提交`、`该 commit`、`主要改动如下`、`如题`。
- 严禁编造 Issue/PR 编号。

## 7. 正反例参考
- 微小改动：
  - Bad: `chore: 更新依赖并优化代码格式，提升可读性`
  - Good: `chore(deps): 升级 axios 至 1.7.2`
- 有技术根因的修复：
  - Bad: `fix(tts): 修改 infer.py 中的循环逻辑，新增 split_text 函数`
  - Good:
    fix(tts): 长文本按标点分段推理，避免显存溢出

    - 推理前按标点自动切分（受 `MAX_CHUNK_LEN` 控制，默认 200），分段合成后拼接
    - 每段推理结束后主动释放显存缓存，防止长文本触发 CUDA OOM
- 无外部背景的业务调整（不编造 Why）：
  - Bad: `feat(order): 为提升用户体验，将支付超时时间从 30 分钟调整为 15 分钟`
  - Good: `feat(order): 将支付超时配置 `ORDER_PAY_TIMEOUT_MIN` 默认值由 30 调整为 15`
