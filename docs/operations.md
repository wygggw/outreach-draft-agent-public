# 运维与部署

## 发布前验证

从 `agent/` 目录运行：

```powershell
uv run pytest
uv run ruff check .
uv run mypy outreach_agent
uv lock --check
uv run python -m scripts.check_quality_gate --json
docker compose config --quiet
```

当前质量门禁核验冻结案例哈希、结构回归、非 Fake 模型 14 案例运行和开发者自评。开发者自评达到数值门槛只支持本地候选验收，不能替代独立评审或公司发布批准。不要通过修改案例、降低阈值或把 FakeLLM 标成真实 provider 绕过门禁。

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

接近生产的候选配置只接受已完成当前自评的 `r35`；正式对外发布前仍需完成独立评审和公司部署批准。密钥必须来自未跟踪的 `.env` 或部署平台 secret manager。

## 部署

```powershell
cd .\agent
.\scripts\deploy.ps1
```

脚本先检查当前候选质量门禁，再验证 Compose，最后在本机构建和启动。容器只绑定 `127.0.0.1:8000`，因此不构成公网部署。公网入口需要另行完成独立评审，并配置公司批准的 TLS 网关、调用方身份、速率限制和审计。

本机生产 Portal 固定入口为 <http://127.0.0.1:8000/portal>。不要继续使用旧的 `http://127.0.0.1:4173` 页面。

## 运行检查

- `GET /health`：进程存活；
- `GET /ready`：配置和应用启动成功；
- `GET /metrics`：HTTP/LLM 状态、耗时、重试和 token；
- 所有响应包含 `X-Request-ID`；
- 日志不记录联系人资料、文件正文、Prompt、生成正文或密钥。

## 常见故障

| 现象 | 状态 | 排查 |
| --- | --- | --- |
| API Key 缺失或错误 | 401 | 检查 secret 注入 |
| 请求体过大 | 413 | 减少文件或正文 |
| 文件异常 | 4xx | 核对格式、签名、页数和压缩比 |
| provider 401/403 | 502 | 用 request ID 核对 provider 配置 |
| provider 429/5xx | 重试后 502/504 | 检查限流、重试和总截止时间 |
| provider JSON 不合约 | 502 | 核对 JSON/schema 能力 |
| 页面显示 `Failed to fetch` | 浏览器未连接 API | 确认使用 `/portal` 正式入口，并检查 `/portal-api` 反向代理 |

## 回滚

记录每次部署的镜像 digest、Git commit、Prompt 和模型配置。出现回归时停止导流，恢复上一个已验证镜像，保留无敏感信息的 request ID、时间窗和指标，再重新运行自动测试、固定评测和人工复核。
