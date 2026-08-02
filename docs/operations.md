# 运维与部署

## 发布前验证

从 `agent/` 目录运行：

```powershell
uv run pytest
uv run ruff check .
uv run mypy outreach_agent
uv lock --check
docker compose config --quiet
```

公开仓库只提供代码与通用测试；正式部署仍需要组织自己的模型评测、人工复核、安全审批和回滚演练。

## 生产配置

```dotenv
APP_ENV=production
APP_API_KEY=<至少 24 字符的随机值>
APP_ENABLE_DEMO=false
APP_ENABLE_DOCS=false
APP_ENABLE_PORTAL=true
OUTREACH_PROMPT_VARIANT=r35
LLM_PROVIDER=openai_compatible
LLM_MODEL=<批准的模型>
LLM_BASE_URL=<批准的 endpoint>
LLM_API_KEY=<如 endpoint 要求则提供>
LLM_JSON_MODE=true
LLM_JSON_SCHEMA_MODE=false
LLM_EMBED_SCHEMA_IN_PROMPT=true
LLM_REASONING_EFFORT=medium
```

密钥必须来自未跟踪的 `.env` 或部署平台 secret manager。公网入口还需要 TLS 网关、调用方身份、workspace RBAC、速率限制、审计与数据保留策略。

## 本地容器验证

```powershell
cd .\agent
docker compose config --quiet
docker compose up --build
```

默认 Compose 只绑定 `127.0.0.1:8000`，不构成公网部署。

## 运行检查

- `GET /health`：进程存活；
- `GET /ready`：配置和应用启动成功；
- `GET /metrics`：HTTP/LLM 状态、耗时、重试和 token；
- 所有响应包含 `X-Request-ID`；
- 日志不记录联系人资料、文件正文、Prompt、生成正文或密钥。

## 回滚

记录每次部署的镜像 digest、Git commit、Prompt、模型和 AI 配置版本。出现回归时停止导流，恢复上一个已验证镜像，并使用无敏感信息的 request ID、时间窗和指标排查。
