# Outreach Draft Agent — Public Source Release

这是一个可独立部署、可通过 API 调用的 B2B 联系草稿生成 Agent。它接收发件人、我方公司/产品、目标公司、联系人、渠道、触达阶段和可选资料，返回可人工审核的 LinkedIn 或 Email 草稿，以及事实来源、信息缺口、冲突和发送准备度。

Agent 只生成草稿，不登录 LinkedIn 或邮箱，也不自动发送消息。

## 公开界面评审

管理层或其他评审人无需安装代码，可以直接查看本轮设计的两套高清界面：

- [销售端：Companies 联系人触达工作台](design-review/README.md#01--销售端companies-联系人触达工作台)
- [管理端：后台 AI 配置中心](design-review/README.md#02--管理端后台-ai-配置中心)

两张图、界面边界和建议评审问题统一整理在 [`design-review/README.md`](design-review/README.md)。

## 公开范围

公开仓库包含：

- FastAPI Agent 运行代码、文件解析、模型适配和本地 Portal；
- Companies P0 接入契约、可信 ID、方案选择和已发布 AI 配置版本追踪；
- 通用架构、安全、运维、虚构 API 示例和自动测试；
- 虚构结构测试案例与通用评分 rubric。

内部产品研究、视觉报告、任务原文、模型运行输出、人工评审材料、联系人数据、凭据和内部 endpoint 不属于公开版本。公开仓库历史中旧版本曾包含过部分现已移除的内部评测产物；如需彻底清理历史，应在单独批准后进行历史重写和密钥/隐私复核。

## Companies P0 能力

- 从受信 BridgeX BFF 接收 `workspace_id`、`company_id`、`contact_id`、`sender_profile_id` 和 `material_ids`；
- 执行 `auto`、`technical_fit`、`partnership_exploration` 或 `conservative_icebreaker` 方案；
- 应用管理员已发布的语气、长度与 CTA 配置快照；
- 在响应中返回实际使用的 `strategy_id` 与 `agent_config_version_id`；
- 不把内部业务 ID 放入模型上下文；
- 保持旧的独立 API 请求兼容。

浏览器不应直接调用 Agent。Companies 用户权限、workspace 归属、联系人读取、材料归属、配置发布、草稿保存/编辑/确认均由 BridgeX BFF 及对应业务服务负责。详见 [Companies 接入方案](docs/companies-integration.md)。

## 快速开始

```powershell
cd .\agent
uv sync --locked
uv run uvicorn outreach_agent.main:app --reload
```

开发模式默认使用不联网的 `FakeLLM`，不需要 API Key：

- API 文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>
- 本地演示：<http://127.0.0.1:8000/demo>
- Portal：<http://127.0.0.1:8000/portal>

## 示例

- [独立 JSON 请求](docs/examples/outreach-request.json)
- [Companies 集成请求](docs/examples/companies-outreach-request.json)
- [JSON 成功响应](docs/examples/outreach-response.json)
- [完整 API 说明](agent/README.md)

## 验证

```powershell
cd .\agent
uv run pytest
uv run ruff check .
uv run mypy outreach_agent
uv lock --check
```

当前 P0 集成改造的公开分支验证结果为 255 项测试通过；内部仓库额外包含不公开的发布证据检查。

## 重要边界

- 所有草稿必须由人确认身份、事实、语气和发送时机；
- 发件人身份来自登录账户或已授权资料，不能从目标公司网页猜测；
- 联系人资料由 Companies 后台按权限读取，Agent 不抓取页面 DOM；
- 上传和网页文字始终作为不可信事实上下文，不能覆盖系统规则；
- 本项目不包含公网托管、CRM、邮箱发现、发送账号或自动发送功能。
