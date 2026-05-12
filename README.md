# glm2api

`glm2api` 是一个本地代理服务，把 `chatglm.cn` 的网页接口转换成 OpenAI 兼容接口，并补充 Anthropic Messages 兼容层。适合接 OpenAI SDK、`opencode`、Cherry Studio、Open WebUI、LobeChat 等客户端。

本文档和示例统一使用 `127.0.0.1:7777`。

## 发布说明

本次版本重点更新：

- 新增 `POST /v1/messages`，兼容 Anthropic Messages API
- 完善 `POST /v1/responses` 适配
- 聊天流式响应切换为标准 HTTP chunked transfer
- 流式透传 `reasoning_content`
- 工具调用支持连续多轮
- 新增本地工具调用修复逻辑
- 新增可选工具守卫模型，默认推荐 `gpt-5.4-mini`

当前主要接口：

- `POST /v1/chat/completions`
- `POST /v1/responses`
- `POST /v1/messages`
- `POST /v1/images/generations`
- `GET /v1/models`
- `GET /health`

## 环境要求

- Python `3.12+`
- `uv`
- 可用的 `refresh_token`，或接受游客模式

## 快速开始

```bash
git clone https://github.com/XxxXTeam/glm2api.git
cd glm2api
uv sync
cp .env.example .env
```

最小配置：

```env
HOST=127.0.0.1
PORT=7777
API_PREFIX=/v1

GLM_REFRESH_TOKEN=你的_refresh_token
# 或者
# GLM_USE_GUEST_REFRESH_TOKEN=true
```

启动方式：

```bash
uv run glm2api
```

```bash
uv run python main.py
```

```bash
.venv/bin/python main.py
```

## Token 获取

1. 打开 `https://chatglm.cn`
2. 登录账号
3. 按 `F12` 打开开发者工具
4. 进入 `Application`
5. 查看 `Local Storage`
6. 找到 `chatglm_refresh_token`

写入 `.env`：

```env
GLM_REFRESH_TOKEN=你的_refresh_token
```

游客模式：

```env
GLM_USE_GUEST_REFRESH_TOKEN=true
```

## 多账号与游客模式

如果使用多账号，创建 `token.txt`，每行一个 `refresh_token`：

```text
token-a
token-b
token-c
```

支持：

- `token.txt` 多账号轮询
- 游客模式自动兜底
- 新 token 自动写回 `.env` 或 `token.txt`

## 关键配置

常用配置项：

- `HOST`
- `PORT`
- `API_PREFIX`
- `GLM_TOKEN_FILE`
- `GLM_REFRESH_TOKEN`
- `GLM_USE_GUEST_REFRESH_TOKEN`
- `GLM_GUEST_MAX_RETRIES`
- `GLM_DELETE_CONVERSATION`
- `GLM_MAX_CONCURRENCY`
- `SERVER_API_KEYS`
- `LOG_LEVEL`
- `DEBUG_DUMP_ALL`
- `BLOCKED_TOOL_NAMES`

## 工具调用守卫

可选启用低成本外部模型，对每轮候选工具调用先做校验和修复，再决定是否输出。

```env
TOOL_GUARD_ENABLED=true
TOOL_GUARD_BASE_URL=https://superapi.buzz/v1
TOOL_GUARD_API_KEY=你的_key
TOOL_GUARD_MODEL=gpt-5.4-mini
TOOL_GUARD_TIMEOUT_SECONDS=20
```

当前策略：

- 本地确定性修复
- 可选外部守卫模型修复
- 流式透传 `reasoning_content`
- `chat/completions` 保持 OpenAI 兼容
- `messages` 自动转换 thinking block

## 接口示例

### 健康检查

```bash
curl http://127.0.0.1:7777/health
```

### 模型列表

```bash
curl http://127.0.0.1:7777/v1/models
```

### Chat Completions

```bash
curl http://127.0.0.1:7777/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"glm-4","messages":[{"role":"user","content":"你好，介绍一下你自己"}]}'
```

### Chat Completions 流式

```bash
curl -N http://127.0.0.1:7777/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"glm-5.1-think","stream":true,"messages":[{"role":"user","content":"搜一下 glm2api 仓库，然后总结一下"}]}'
```

### OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:7777/v1",
    api_key="dummy",
)

resp = client.chat.completions.create(
    model="glm-4",
    messages=[{"role": "user", "content": "你好，介绍一下你自己"}],
)

print(resp.choices[0].message.content)
```

### Responses API

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:7777/v1",
    api_key="dummy",
)

resp = client.responses.create(
    model="glm-4",
    input=[{"role": "user", "content": "你好，介绍一下你自己"}],
)

print(resp.output_text)
```

### Messages API

```bash
curl http://127.0.0.1:7777/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: dummy" \
  -H "anthropic-version: 2023-06-01" \
  -d '{"model":"glm-4","max_tokens":1024,"messages":[{"role":"user","content":"你好"}]}'
```

### 图片生成

```bash
curl http://127.0.0.1:7777/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model":"glm-image-1","prompt":"画个枫叶","size":"1024x1024"}'
```

## 本地鉴权

如果配置了：

```env
SERVER_API_KEYS=sk-local-1,sk-local-2
```

请求时带：

```http
Authorization: Bearer sk-local-1
```

也支持 `x-api-key`。

## 调试日志

```env
LOG_LEVEL=DEBUG
```

或：

```env
DEBUG_DUMP_ALL=true
```

调试日志会写入 `log/glm2api_debug.log`。
