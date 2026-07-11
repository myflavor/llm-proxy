# LLM Proxy

一个轻量级的 LLM API 代理服务，支持 OpenAI Chat Completions、Anthropic Messages 和 OpenAI Responses 三协议入口，通过 IR（中间表示）自动处理上游协议转换。

## 功能特性

- 🔄 **三协议支持**：同时提供 OpenAI (`/v1/chat/completions`)、Anthropic (`/v1/messages`) 和 Responses (`/v1/responses`) 接口
- 🔀 **自动协议转换**：客户端和上游协议可任意组合，代理自动处理转换
- 🏗️ **IR 架构**：通过中间表示解耦各格式，加新格式只需 2 个转换函数
- 🚀 高性能并发处理
- 📝 流式响应支持（SSE）
- 🔧 灵活的模型路由配置
- 🔑 统一的 API Key 认证
- 🎯 支持多个上游提供商（OpenAI、Anthropic 等）
- 🔧 Tool calling 跨协议转换
- 🖼️ 图片/多模态内容支持
- 📐 结构化输出（response_format）透传
- ❤️ 健康检查端点（`/health`）

## 快速开始

### 配置

编辑 `config.yaml`：

```yaml
server:
  port: 5000
  api_key: sk-your-secret-key
  timeout_minutes: 10
  bug_report: true

providers:
  - name: opencode
    type: openai
    base_url: https://opencode.ai/zen/v1
    api_key: public
    match: "-free"
    strip: "-free"

models:
  - name: gpt-4
    type: openai
    model: gpt-4
    api_key: sk-your-openai-key
    base_url: https://api.openai.com/v1

  - name: claude-sonnet
    type: anthropic
    model: claude-sonnet-4-20250514
    api_key: sk-ant-key
    base_url: https://api.anthropic.com
    override_headers:
      anthropic-beta: interleaved-thinking-2025-05-14

  - name: gpt-5-responses
    type: responses
    model: gpt-5
    api_key: sk-your-openai-key
    base_url: https://api.openai.com/v1
```

### 运行

```bash
# Linux/macOS
./llm-proxy config.yaml

# Windows
llm-proxy.exe config.yaml
```

服务默认在 `http://localhost:5000` 启动（可通过环境变量 `PORT` 覆盖）。

## 三种协议

### 1. OpenAI Chat Completions

```bash
curl http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-your-secret-key" \
  -d '{
    "model": "gpt-4",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### 2. Anthropic Messages

```bash
curl http://localhost:5000/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: sk-your-secret-key" \
  -d '{
    "model": "claude-sonnet",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### 3. OpenAI Responses

```bash
curl http://localhost:5000/v1/responses \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-your-secret-key" \
  -d '{
    "model": "gpt-5-responses",
    "input": "Hello!"
  }'
```

### 流式响应

三种协议都支持流式，加 `"stream": true` 即可。

### 查询可用模型

```bash
curl http://localhost:5000/v1/models \
  -H "Authorization: Bearer sk-your-secret-key"
```

### 健康检查

```bash
curl http://localhost:5000/health
# {"ok":true,"models":3}
```

### 路由别名

所有端点同时注册了 `/v1` 前缀和无前缀版本，均可使用：
- `/v1/chat/completions` 或 `/chat/completions`
- `/v1/messages` 或 `/messages`
- `/v1/responses` 或 `/responses`
- `/v1/models` 或 `/models`

## 已知限制

- **`previous_response_id` 仅在 Responses → Responses 路径下支持**。Chat Completions 和 Anthropic 协议没有"服务端维护会话状态"的概念，无法将 `previous_response_id` 映射到等价物——跨协议转换时请求会返回明确错误。如果你需要多轮对话，用传统的 `messages[]` 数组方式自行维护上下文。
- 请求体大小限制为 32MB

## Bug Report

开启 `bug_report` 后，代理在以下上游错误时自动保存诊断信息到 `bugreports/` 目录：

- **400 / 422** — 上游返回请求错误（可能是协议转换 bug 或上游模型故障）
- **>= 500** — 上游内部服务器错误
- **传输失败** — 上游不可达或 DNS 解析失败

以下情况**不会**记录 bug report（属于正常客户端/环境问题）：
- 401 / 403 / 404 / 429 等客户端/限流错误
- 客户端主动断开连接（context canceled）

每个 bug report 是一个 JSON 文件，包含：
- 请求 ID、时间戳、HTTP 方法/路径
- 模型名和上游 URL
- 上游响应状态码和错误信息
- 客户端原始请求体和代理转换后的上游请求体

```bash
# 开启 bug report 的三种方式
# 1. config.yaml
server:
  bug_report: true

# 2. 环境变量
export LLM_PROXY_BUG_REPORT=1

# 3. config.yaml + 环境变量（任一为 true 即生效）
```

## 配置说明

### Server

| 字段 | 说明 | 默认值 |
|------|------|--------|
| `port` | 监听端口（环境变量 `PORT` 可覆盖） | `5000` |
| `api_key` | 客户端认证密钥，留空则不需要认证 | - |
| `timeout_minutes` | 上游 HTTP 客户端超时时间（分钟） | `10` |
| `bug_report` | 上游错误时自动写 bugreports/ 目录（也可通过环境变量 `LLM_PROXY_BUG_REPORT=1` 开启） | `false` |

### Providers

从上游的 `/models` 端点自动发现模型。客户端模型名为 `{name}/{model_id}`。

| 字段 | 必填 | 说明 |
|------|------|------|
| `name` | ✅ | 前缀名，用于拼接客户端模型名（如 `opencode`） |
| `type` | ✅ | 上游协议：`openai` / `anthropic` / `responses` |
| `base_url` | ✅ | 上游 API 基础 URL |
| `api_key` | ✅ | 上游 API 密钥，支持 `${ENV_VAR}` |
| `match` | ❌ | 正则表达式，只注册匹配的模型（不填则注册全部） |
| `strip` | ❌ | 正则表达式，匹配到的部分会从 model id 中删除（如 `-free$` 去后缀、`^prefix-` 去前缀），上游实际模型名不变 |
| `override_headers` | ❌ | 覆盖/追加到上游请求的自定义头（key-value），值支持 `${ENV_VAR}`；同名键会覆盖标准头（`Authorization` / `x-api-key` / `anthropic-version` 等） |
| `override_params` | ❌ | 覆盖/注入到上游请求体的参数（key-value） |
| `drop_params` | ❌ | 丢弃的参数列表（`[]string`）；`thinking`/`tool_choice` 作用于 IR 层，其它名称删请求体顶层 key |
| `drop_headers` | ❌ | 从上游请求删除的请求头名列表（`[]string`） |

示例：配置 `name: opencode` 后，上游的 `claude-sonnet-4-5` 会注册为 `opencode/claude-sonnet-4-5`；再加 `strip: "-free$"`，上游的 `mimo-v2.5-free` 会注册为 `opencode/mimo-v2.5`（请求上游时仍用 `mimo-v2.5-free`）。

### Models

手动定义单个模型，适合不提供 `/models` 接口的上游或需要自定义参数的场景。

| 字段 | 必填 | 说明 |
|------|------|------|
| `name` | ✅ | 客户端请求时使用的模型名 |
| `type` | ✅ | 上游协议：`openai` / `anthropic` / `responses` |
| `model` | ✅ | 上游实际的模型名 |
| `api_key` | ✅ | 上游 API 密钥，支持 `${ENV_VAR}` |
| `base_url` | ✅ | 上游 API 基础 URL |
| `drop_params` | ❌ | 丢弃的参数列表（`[]string`）；`thinking`/`tool_choice` 作用于 IR 层，其它名称删请求体顶层 key |
| `drop_headers` | ❌ | 从上游请求删除的请求头名列表（`[]string`） |
| `override_params` | ❌ | 覆盖/注入到上游请求体的参数（key-value） |
| `override_headers` | ❌ | 覆盖/追加到上游请求的自定义头（key-value），值支持 `${ENV_VAR}`；同名键会覆盖标准头 |

### 请求参数与请求头的丢弃 / 覆盖

代理在把请求发给上游前，可对**请求体参数**和**请求头**做丢弃与覆盖。处理顺序固定为：

```
客户端原始请求  ->  IR 转换（跨协议时）  ->  drop  ->  override  ->  发往上游
```

即**先删后盖**：`drop_*` 先删掉指定字段，`override_*` 再覆盖/注入。这样可以用 `override_*` 重新加回某个被 `drop_*` 删掉的字段。

| 字段 | 作用对象 | 类型 | 行为 |
|------|---------|------|------|
| `drop_params` | 请求体 | `[]string` | 丢弃列出的参数。`thinking`、`tool_choice` 作用于 IR 层（不向上游发送 thinking / tool_choice 相关请求参数）；其它任意名称删除请求体顶层 key（含客户端传入的、IR 转换产生的） |
| `override_params` | 请求体 | map | 覆盖/注入 key-value，同名 key 覆盖已有值 |
| `drop_headers` | 请求头 | `[]string` | 删除列出的请求头（含代理默认填的 `Authorization` / `x-api-key` / `anthropic-version` 等） |
| `override_headers` | 请求头 | map | 覆盖/注入请求头，同名键覆盖已有值；值支持 `${ENV_VAR}` |

适用范围：**所有路径**都生效，包括跨协议转换路径和同协议透传路径。`drop_*` / `override_*` 对参数和头分别独立按 drop->override 顺序应用。

> 说明：本版重构了参数/头控制字段。旧的 `extra_params` / `extra_headers` 已重命名为 `override_params` / `override_headers`；旧的布尔 `drop_params` 改为 `[]string` 列表（可自由指定要丢弃的参数），并与原 `remove_params` / `remove_headers` 合并为 `drop_params` / `drop_headers`。

常见用法：

- **丢弃上游不认的参数**：客户端传了 `top_k` 但上游报错 -> `drop_params: [top_k]`。
- **解决 max_tokens / max_completion_tokens 冲突**：代理向 OpenAI 协议上游同时发送 `max_tokens` 和 `max_completion_tokens`（兼顾新旧上游）。少数上游（如火山方舟 doubao）拒绝两者同时存在，此时用 `drop_params: [max_completion_tokens]`（或 `[max_tokens]`）删掉上游不认的那个。
- **不向上游发送 thinking**：上游强制开了 thinking 想关掉，或上游不支持 -> `drop_params: [thinking]`（代理不再发送 reasoning/thinking 请求参数）。
- **不向上游发送 tool_choice**：`drop_params: [tool_choice]`。
- **强制覆盖参数**：固定 `temperature: 0`、限制 `max_tokens` -> `override_params: {temperature: 0, max_tokens: 1024}`（即使客户端传别的值也会被覆盖）。
- **伪装 / 透传请求头**：`override_headers: {User-Agent: tcb-node-sdk/3.18.3, anthropic-beta: interleaved-thinking-2025-05-14}`。
- **删除某个默认头**：不想让上游收到 `User-Agent` -> `drop_headers: [User-Agent]`。

```yaml
models:
  - name: claude-sonnet
    type: anthropic
    model: claude-sonnet-4-20250514
    api_key: sk-ant-xxx
    base_url: https://api.anthropic.com
    override_headers:
      User-Agent: tcb-node-sdk/3.18.3
    override_params:
      temperature: 0
      max_tokens: 1024
    drop_params:
      - top_k
    drop_headers:
      - User-Agent
```

- **`drop_params` 的两层语义**：列表里的 `thinking` 和 `tool_choice` 是特殊名称，作用于 IR 层（控制是否向上游发送 thinking / tool_choice 请求参数）；其它名称一律删除最终请求体的顶层 key。注意：`drop_params: [thinking]` 只影响**请求**是否带 thinking 参数，不影响上游模型自身是否输出 thinking 内容（部分上游如 doubao 会无视请求强制输出 thinking）。
- **`User-Agent` 特例**：Go 的 HTTP 客户端默认会带 `User-Agent: Go-http-client/1.1`，但仅在没有显式设置时才加。配置 `override_headers.User-Agent` 后，上游收到的就是你设置的值；用 `drop_headers: [User-Agent]` 则连默认值一起删掉。
- **环境变量**：`override_headers` 的值支持 `${ENV_VAR}`（与 `api_key` 一致）。

### 协议类型

| protocol | 客户端请求 | 上游端点 |
|----------|----------|---------|
| `openai` | Chat Completions | `{base_url}/chat/completions` |
| `anthropic` | Messages | `{base_url}/v1/messages` |
| `responses` | Responses | `{base_url}/responses` |

### 协议转换矩阵

客户端请求 ↓ / 上游 → | `openai` | `anthropic` | `responses` |
|---|---|---|---|
| **Chat Completions** | 直接转发 | 自动转换 | 自动转换 |
| **Messages** | 自动转换 | 直接转发 | 自动转换 |
| **Responses** | 自动转换 | 自动转换 | 直接转发 |

## Thinking / Effort 支持

代理支持跨协议的 thinking effort 参数转换：

| 客户端格式 | effort 字段 | 值 |
|-----------|------------|---|
| Anthropic Messages | `output_config.effort` | `none` / `low` / `medium` / `high` / `xhigh` / `max` / `ultracode` |
| OpenAI Responses | `reasoning.effort` | `none` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max` / `ultracode` |
| OpenAI Chat Completions | `reasoning_effort` | `minimal` / `low` / `medium` / `high` / `xhigh` / `max` / `ultracode` |

effort 值在转换时自动映射，超出目标协议范围的值会降级到最高支持等级。

effort 转换会体现在请求日志中（格式见下文「日志」一节），降级时例如：
```
[a1b2c3d4] effort max → reasoning_effort=xhigh (clamped)
```

## 日志

每个请求的日志都带一个短请求 ID（如 `[a1b2c3d4]`），并发请求也能区分归属。每行在信息产生时立即输出，而非全部堆到请求结束——所以长流式请求进行中就能看到模型路由和 effort。

```
2026/07/03 22:20:58 [8534c34d] POST /v1/messages in=135B
2026/07/03 22:20:58 [8534c34d] model fast-models → big-pickle (via opencode/big-pickle)
2026/07/03 22:20:58 [8534c34d] effort high → reasoning_effort
2026/07/03 22:20:59 [8534c34d] status=200 time=1.346s out=371B
```

| 行 | 时机 | 含义 |
|----|------|------|
| `POST <path> in=<size>` | 收到请求 | 请求开始即输出，长请求也能看到它在跑 |
| `model <客户端模型> → <上游模型>` | 解析出 provider 后、调上游前 | 命中分组时附带 `(via <成员名>)` |
| `effort <源值> → <目标字段>` | 协议转换时（仅请求带 effort 时出现） | 降级时显示目标值并标 `(clamped)`，如 `effort max → reasoning_effort=xhigh (clamped)` |
| `status=<code> time=<耗时> out=<size>` | 请求结束 | 状态码、总耗时、响应体大小 |

启动/加载阶段的日志没有请求 ID（此时还没有请求），只有日期时间。开启 `bug_report` 时，保存成功会追加一行 `bugreport → <文件名>`，失败则为 `bugreport save err: ...`。

## 架构

```
客户端请求 → Handler → IR(中间表示) → 上游格式 → 上游 API
上游响应   → IR(中间表示) → 客户端格式 → 客户端
```

所有格式通过 IR 互转，每加一种新格式只需实现：
1. `formatToIR()` — 请求转换
2. `irToFormat()` — 响应转换

流式传输通过 IR 流式事件桥接，不经过完整 IR 缓冲。

### 文件结构

| 文件 | 职责 |
|------|------|
| `ir.go` | IR 中间表示类型定义 |
| `config.go` | 配置解析 |
| `utils.go` | 公共工具函数、Anthropic 类型定义 |
| `convert.go` | 所有 IR 转换函数（各格式 ↔ IR） |
| `middleware.go` | 认证、日志、CORS |
| `provider.go` | Provider 注册、模型自动发现、模型查找 |
| `main.go` | 入口、路由注册 |
| `anthropic.go` | Anthropic handler |
| `openai.go` | OpenAI handler + 流式翻译 |
| `responses.go` | Responses handler + 流式翻译 |
| `stream.go` | 流式透传 + SSE 基础设施 |

## 从源码编译

需要 Go 1.26 或更高版本：

```bash
git clone <repository-url>
cd llm-proxy
go build -o llm-proxy

# 交叉编译 Windows
GOOS=windows GOARCH=amd64 go build -o llm-proxy.exe
```

## 许可证

MIT
