# Outreach Draft Agent Runtime

本目录包含当前候选 FastAPI 服务、销售 Portal、R3.5 Prompt、OpenAI-compatible 模型适配、文件解析、安全控制、测试和容器配置。

## 能力

- LinkedIn 与 Email；
- `first_touch`、`follow_up`、`re_engagement`；
- 发件人、我方公司、产品、目标公司和联系人结构化输入；
- 自然语言写作要求；
- PDF、DOCX、PPTX、TXT、Markdown 文件输入；
- 联系人角色、公司—产品匹配、CTA、信息缺口和冲突分析；
- `ready_for_review`、`review_required`、`needs_more_information`、`not_recommended`；
- 明显不匹配时强制 `draft.suppressed=true`；
- 事实来源追踪；
- 可选目标公司公开信息预览；
- 超时、有限重试、统一错误、请求 ID、日志和指标；
- 只读、非 root 容器候选。

本服务只生成草稿，不发送消息。

## 本地启动

```powershell
uv sync --locked
uv run uvicorn outreach_agent.main:app --reload
```

默认配置使用 `FakeLLM`，不需要 API Key，也不会联网。复制 `.env.example` 为 `.env` 后可以设置本地覆盖；`.env` 已被 Git 忽略。

本地验收推荐使用这条 `uv` 路径。评审人只需要从 GitHub clone 或下载仓库，安装 `uv`，然后执行上述两条命令；不要求同时验证 Docker。

开发入口：

- `GET /health`
- `GET /ready`
- `GET /metrics`
- `GET /docs`
- `GET /demo`
- `POST /v1/outreach/generate`
- `POST /v1/outreach/generate-with-files`
- `POST /v1/materials/extract`
- `GET /v1/research/status`
- `POST /v1/research/preview`

## API 调用示例

以下示例全部使用虚构资料。先从 `agent/` 目录启动本地服务：

```powershell
uv sync --locked
uv run uvicorn outreach_agent.main:app --reload
```

本地默认使用 FakeLLM，不需要 API Key，也不会联网。它用于验证接口契约、结构化输出和安全流程，不代表 `r35` 的真实文案质量；正式候选的模型运行证据位于 `evaluation/model-run/`。

### 健康检查

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

返回：

```json
{
  "status": "ok"
}
```

### 生成 Email 草稿

仓库提供可直接使用的虚构请求文件 [`docs/examples/outreach-request.json`](../docs/examples/outreach-request.json)。从 `agent/` 目录运行：

```powershell
$payload = Get-Content -Raw -Encoding UTF8 "..\docs\examples\outreach-request.json"
$headers = @{ "X-Request-ID" = "docs-example-001" }
$response = Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/v1/outreach/generate" `
  -Method Post `
  -ContentType "application/json" `
  -Headers $headers `
  -Body $payload
$response | ConvertTo-Json -Depth 10
```

开发模式的实际示例响应（同一份内容也保存在 [`docs/examples/outreach-response.json`](../docs/examples/outreach-response.json)）：

```json
{
  "channel": "email",
  "stage": "first_touch",
  "language": "English",
  "draft": {
    "subject": "Early Process Development and Target Therapeutics",
    "body": "Hi Alex Morgan,\n\nI'm Jordan Lee from Example Bio Services. We provide Early Process Development. Based on the supplied context, would a short approved overview be useful for assessing relevance?",
    "suppressed": false
  },
  "send_readiness": {
    "status": "ready_for_review",
    "recommendation": "Review the draft and listed gaps before sending.",
    "reasons": [
      "The supplied identity, company, product, and role context support a reviewable draft."
    ],
    "required_actions": [
      "Complete human review before any sending action."
    ]
  },
  "strategy": {
    "angle": "Conservative r_and_d_scientific outreach angle",
    "value_sentence": "The draft lets Target Therapeutics assess whether Early Process Development is relevant without assuming a need.",
    "rationale": "Stage-C deterministic routing selected the policy modules; FakeLLM only verifies the API contract and hard gates.",
    "cta": "Would a short approved overview be useful for assessing relevance?"
  },
  "analysis": {
    "contact_role": "r_and_d_scientific",
    "match_status": "supported_candidate",
    "cta_level": "relevance_check",
    "commitment_level": "no_interaction",
    "evidence_signals": [
      {
        "fact": "A fictional biotechnology company.",
        "source_field": "target_company.description"
      },
      {
        "fact": "R&D Director",
        "source_field": "contact.title"
      },
      {
        "fact": "Documented quality process",
        "source_field": "product.proof_points[0]"
      }
    ]
  },
  "facts_used": [
    {
      "fact": "Example Bio Services",
      "source_field": "sender_company.name"
    },
    {
      "fact": "Early Process Development",
      "source_field": "product.name"
    },
    {
      "fact": "Target Therapeutics",
      "source_field": "target_company.name"
    }
  ],
  "assumptions": [],
  "missing_information": [],
  "conflicts": [],
  "warnings": [
    "Development-only FakeLLM output; not a sales-quality baseline."
  ],
  "generation": {
    "provider": "fake",
    "model": "fake-model",
    "prompt_version": "stage-c-v0.2",
    "request_id": "docs-example-001",
    "duration_ms": 0,
    "retry_count": 0,
    "input_tokens": null,
    "output_tokens": null
  }
}
```

`duration_ms` 和自动生成的 `request_id` 可能随请求变化。调用方也可以自己提供符合 `[A-Za-z0-9._-]` 约束的 `X-Request-ID`。

### 带文件生成

仓库同时提供虚构文本文件 [`docs/examples/sample-product.txt`](../docs/examples/sample-product.txt)。从 `agent/` 目录使用系统自带的 `curl.exe`：

```powershell
curl.exe --silent --show-error --fail-with-body `
  -X POST "http://127.0.0.1:8000/v1/outreach/generate-with-files" `
  -H "X-Request-ID: docs-files-001" `
  -F "payload=<../docs/examples/outreach-request.json;type=application/json" `
  -F "files=@../docs/examples/sample-product.txt;type=text/plain"
```

`payload` 是 JSON 字符串，`files` 可以重复 1–5 次。响应格式与普通生成接口相同；上传材料会先经过类型、大小、页数、字符数和压缩比限制，再作为不可信参考内容进入生成上下文。

### API Key

开发模式在 `APP_API_KEY` 为空时不要求认证。如果环境已设置 API Key，需要增加请求头：

```powershell
$headers = @{
  "X-Request-ID" = "docs-example-001"
  "X-API-Key" = "<通过安全渠道获得的测试凭据>"
}
```

真实 Key 只能通过未提交的 `.env`、secret manager 或公司批准的安全渠道提供，不能写入请求示例或 Git。

### 错误格式

所有 API 错误使用统一 envelope。例如请求缺少必填字段时返回 HTTP `422`：

```json
{
  "error": {
    "code": "validation_error",
    "message": "The request did not match the API contract.",
    "request_id": "docs-validation-001",
    "details": [
      {
        "type": "missing",
        "location": [
          "body",
          "stage"
        ],
        "message": "Field required"
      }
    ]
  }
}
```

常见状态：

| HTTP | `error.code` | 含义 |
| --- | --- | --- |
| `401` | `authentication_required` | 缺少或使用了错误的 `X-API-Key` |
| `413` | `request_too_large` | 请求体或上传内容超过限制 |
| `422` | `validation_error` / `invalid_payload` | JSON 字段、类型或 multipart payload 不符合契约 |
| `4xx` | 文件错误码 | 文件格式、签名、页数、加密或资源限制不符合要求 |
| `502` | `llm_failure` / `invalid_llm_output` | 模型调用失败或返回内容无法使用 |
| `504` | `llm_timeout` | 模型没有在总截止时间内完成 |
| `500` | `internal_error` | 未预期的服务错误；具体内部信息不会返回给调用方 |

每个响应都会带 `X-Request-ID` 响应头，错误正文也包含同一个 ID，便于在不记录联系人正文的情况下排查。

## 输入原则

Portal 明确区分三类资料：

1. 发件人与我方公司/产品；
2. 目标联系人；
3. 目标公司。

发件人姓名、职位、公司和产品均可编辑，不再由页面硬编码。独立版需要手动填写；接入已有网站时，可由已认证的登录账户或 CRM 调用 `window.prefillOutreachSender(profile)` 自动预填。所有预填字段仍在页面中可见、可修改并需要人工确认。目标公司网站只用于目标公司研究，不能用于推断发件人身份。

示例：

```javascript
window.prefillOutreachSender({
  name: "Lucía Fernández",
  title: "Business Development Lead",
  sender_company: {
    name: "Andes BioSolutions",
    description: "A life-science services company.",
    website: "https://example.com"
  },
  product: {
    name: "Early Development Advisory",
    description: "Supports evidence-based development planning.",
    proof_points: ["Documented stage-gated review"],
    limitations: ["Do not claim unverified manufacturing capacity"]
  }
});
```

页面中的三个方案是可选资料模板，不是业务分类上限；“自定义方案”可以填写任意销售场景。

联系人至少需要 LinkedIn URL，或足以识别角色的已有信息。只有资料不足时，Agent 会保守生成或返回 `needs_more_information`，不会静默补全。

## 模型配置

接近生产的候选运行固定使用已完成开发者自评的 Prompt；对外正式发布仍需独立评审：

```dotenv
APP_ENV=production
APP_API_KEY=<至少 24 字符的随机值>
APP_ENABLE_DEMO=false
APP_ENABLE_DOCS=false
APP_ENABLE_PORTAL=true
OUTREACH_PROMPT_VARIANT=r35
LLM_PROVIDER=openai_compatible
LLM_MODEL=<批准的模型>
LLM_BASE_URL=<OpenAI-compatible API 根地址>
LLM_API_KEY=<如 endpoint 要求则提供>
LLM_API_MODE=chat_completions
LLM_JSON_MODE=true
LLM_JSON_SCHEMA_MODE=false
LLM_EMBED_SCHEMA_IN_PROMPT=true
LLM_REASONING_EFFORT=medium
```

`LLM_API_MODE=chat_completions` 使用传统同步 `/chat/completions`；BridgeX
Codex channel 等只接受流式 `/responses` 的 endpoint 应设置为
`LLM_API_MODE=responses_stream`。

对于要求流式 `/responses` 且可能短暂过载的 provider，推荐在未提交的 `.env` 中使用以下非敏感配置：

```dotenv
LLM_API_MODE=responses_stream
LLM_TIMEOUT_SECONDS=180
LLM_MAX_RETRIES=5
LLM_RETRY_BACKOFF_BASE_SECONDS=2
LLM_RETRY_BACKOFF_MAX_SECONDS=10
LLM_JSON_MODE=true
LLM_JSON_SCHEMA_MODE=true
LLM_EMBED_SCHEMA_IN_PROMPT=false
LLM_REASONING_EFFORT=medium
```

该配置保留 `medium` 推理等级，通过 Responses API 的严格 JSON Schema 约束输出，并对短暂过载进行递增等待；真实 endpoint、模型名和 API Key 仍须通过未提交的 `.env` 或 secret manager 提供。

生产启动会拒绝 FakeLLM、弱 API Key、缺失 endpoint、开放 demo/docs 或非 `r35` Prompt。

## 文件

- 最多 5 个文件；
- 单文件最多 10 MB，总计最多 25 MB；
- 单文件最多提取 50,000 字符，总计最多 100,000 字符；
- PDF 最多 200 页；
- 文件内容作为不可信上下文，不能覆盖系统规则；
- 文件只在请求生命周期内处理，不写入业务数据库。

## 目标公司公开研究

研究默认关闭。启用 Tavily 时配置：

```dotenv
RESEARCH_PROVIDER=tavily
RESEARCH_API_KEY=<secret>
RESEARCH_TIMEOUT_SECONDS=12
RESEARCH_MAX_RESULTS=5
```

研究范围只包括目标公司公开信息。Portal 先展示标题、URL、摘要、来源类型和可信度，用户选择后才进入生成请求。系统不绕过 LinkedIn 登录、反爬或平台限制。

## 测试与质量门禁

```powershell
uv run pytest
uv run ruff check .
uv run mypy outreach_agent
uv lock --check
uv run python -m scripts.check_quality_gate --json
```

离线结构回归：

```powershell
uv run python -m scripts.run_structural_evaluation
```

评测运行器和全新案例演示：

```powershell
uv run python -m scripts.run_evaluation --help
uv run python -m scripts.run_final_demo
```

## 容器

```powershell
docker compose config --quiet
docker compose up --detach --build
```

Compose 固定 `OUTREACH_PROMPT_VARIANT=r35`，仅绑定 `127.0.0.1:8000`，使用只读根文件系统、非 root 用户并移除 Linux capabilities。部署细节见 [`../docs/operations.md`](../docs/operations.md)。

该 Compose 配置不是无密钥的演示模式：启动前需要设置 `APP_API_KEY`、`LLM_MODEL`、`LLM_BASE_URL`，并在 endpoint 要求时通过未提交的 `.env` 或其他安全渠道提供 `LLM_API_KEY`。因此，当前本地验收优先使用 `uv`；只有拿到公司批准的模型配置时才选择 Docker。

容器 Portal 的固定入口是 <http://127.0.0.1:8000/portal>。`4173` 是已经停用的旧本地代理端口，不应继续使用。
