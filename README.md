# Outreach Draft Agent

一个可独立部署、可通过 API 调用的销售联系草稿生成 Agent。它根据发件人及我方公司、产品、目标公司、联系人、触达阶段和自然语言要求，生成可进入人工审核的 LinkedIn 站内信或 Email 草稿。

Agent 会同时返回切入点、CTA、事实来源、假设、信息缺口、冲突和发送前风险。它不登录 LinkedIn 或邮箱，也不自动发送消息。

## 公开交付范围

本仓库是从内部开发仓库导出的单一交付快照，只包含当前候选版本，不包含内部开发历史、真实凭据、真实客户/联系人数据、评审人姓名或内部模型 endpoint。固定评测数据和全新演示案例均为虚构数据。

## 当前候选版本

- Prompt：`stage-c-r3.5-v0.16`（运行变体 `r35`）
- 模型评测：`gpt-5.6-sol`
- 固定案例：14/14 完成，活动错误 0
- 开发者自评：14/14 达到当前数值门槛，总平均分 4.902
- 独立评审：待负责人指定评审人后进行
- 严重编造、无效输出、Hard fail：均为 0
- 自动测试：见下方验证命令

当前候选文案策略是 `r35`。无密钥本地模式使用 FakeLLM 和基础契约 Prompt 验证 API、文件、安全和错误流程；`r35` 的文案质量证据来自仓库中保存的固定模型运行与评测结果。开发者自评分数是阶段性证据，不能替代后续独立评审，也不代表公司已经批准正式发布。

## 目录

```text
.
├── agent/       # FastAPI 服务、Portal、Prompt、LLM 适配、测试和容器配置
├── evaluation/  # 固定案例、模型运行、开发者自评、待评审材料和质量门禁
└── docs/        # 原始任务、评测结论、安全与运维说明
```

历史 Stage A/B/C/D 讨论、旧 Prompt、诊断运行和重复评审产物已从最终目录移除；清理前完整状态保存在 Git 历史中。

## 快速开始

```powershell
cd .\agent
uv sync --locked
uv run uvicorn outreach_agent.main:app --reload
```

开发模式默认使用不联网的 `FakeLLM`：

- API 文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>
- 本地演示：<http://127.0.0.1:8000/demo>
- Portal：<http://127.0.0.1:8000/portal>

生产配置、Portal 和容器启动见 [`agent/README.md`](agent/README.md)。

可复制的 API 示例：

- [JSON 请求](docs/examples/outreach-request.json)
- [JSON 成功响应](docs/examples/outreach-response.json)
- [上传用虚构材料](docs/examples/sample-product.txt)
- [完整调用、文件上传、认证和错误说明](agent/README.md#api-调用示例)

## 当前验收方式

当前采用本地验收，没有在线测试服务。评审人从 GitHub clone 或下载仓库后，优先按上方 `uv` 命令启动；该路径默认使用 `FakeLLM`，不需要真实 API Key，也不会联网。

仓库为 Public，无需额外 GitHub 权限即可查看、clone 或下载。推荐使用 clone，以便保留交付 commit 信息：

```powershell
git clone https://github.com/wygggw/outreach-draft-agent-public.git
cd .\outreach-draft-agent-public
cd .\agent
uv sync --locked
uv run uvicorn outreach_agent.main:app --reload
```

启动后访问 <http://127.0.0.1:8000/health>、<http://127.0.0.1:8000/docs> 或 <http://127.0.0.1:8000/demo>。也可以从 GitHub 下载当前分支的 ZIP，但 ZIP 不包含完整 Git commit 历史，因此正式交付核对更推荐 clone。

Docker 是另一种本地启动方式，不要求评审人与 `uv` 两种都运行。当前 Compose 面向接近生产的配置，需要公司批准的模型 endpoint 和通过安全渠道提供的凭据；详情见 [`agent/README.md`](agent/README.md)。如果后续需要在线测试，再由公司确认部署平台、访问范围、域名、凭据交付方式和环境保留期限。

## 验证

```powershell
cd .\agent
uv run pytest
uv run ruff check .
uv run mypy outreach_agent
uv lock --check
uv run python -m scripts.check_quality_gate --json
```

## 重要边界

- 发件人姓名、职位和我方公司必须由用户确认；独立版手动填写，网站集成可从已登录账户或 CRM 自动预填，但不会从目标公司网站猜测发件人身份。
- 目标公司联网研究只用于预览公开来源，结果由用户选择后才能进入生成上下文。
- 上传文件在内存中解析，不建立联系人数据库。
- 所有草稿都需要人工确认身份、事实、语气和发送时机。
- 当前没有公网部署、自动发送、CRM、邮箱发现或账号控制功能。

详细证据见 [`docs/evaluation-report.md`](docs/evaluation-report.md)，完整原始要求见 [`docs/task-spec.md`](docs/task-spec.md)。
