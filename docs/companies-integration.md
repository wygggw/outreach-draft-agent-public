# Companies × Outreach Agent P0 接入方案

## 1. 这次要实现的产品目标

用户在 BridgeX Companies 的联系人侧栏中，不必重复抄写公司和联系人资料，就能：

1. 确认登录账户对应的发件人身份；
2. 选择渠道、触达阶段、写作方案和语言；
3. 选择已经上传并审核过的公司/产品资料；
4. 补充本次写作要求；
5. 先查看信息缺口和风险，再生成站内信或 Email 草稿；
6. 编辑、保存和人工确认草稿。

P0 到“可审核草稿”为止，不包含 LinkedIn/邮箱登录、自动发送或联系人爬取。

## 2. 三个界面的职责

| 界面 | 使用者 | 负责的内容 | 不负责的内容 |
| --- | --- | --- | --- |
| Companies 联系人侧栏 | 销售用户 | 当前公司/联系人、渠道、阶段、方案、材料、补充要求、预检查和生成 | 不展示模型密钥，不编辑系统 Prompt |
| 我的资料与材料 | 销售用户 | 发件人身份、我方公司/产品资料、已审核材料的上传和选择 | 不保存目标联系人网页快照作为发件人身份 |
| 后台 AI 配置 | BridgeX 管理员 | 发布语气、长度、CTA 偏好及可用策略，形成不可变配置版本 | 普通客户不可见，不直接修改历史草稿 |

独立 Portal 和 Demo 只用于开发验收；正式产品界面应位于 Companies，而不是把 Portal 原样嵌入给客户。

## 3. 推荐系统边界

```mermaid
flowchart LR
    UI["Companies 联系人侧栏"] -->|"用户会话 + 业务 ID"| BFF["BridgeX Input Adapter / BFF"]
    PROFILE["账户、Companies、材料、AI 配置"] -->|"鉴权后解析"| BFF
    BFF -->|"X-API-Key + 可信引用 + 解析后的有界内容"| AGENT["Outreach Agent"]
    AGENT -->|"预检查 / 草稿 / 风险 / 配置追踪"| BFF
    BFF --> DRAFT["Draft Service"]
    DRAFT -->|"读取、编辑、版本、人工确认"| UI
```

关键原则：浏览器不直接调用 Agent。BFF 先按当前用户和 workspace 做权限校验，再读取可信资料、锁定一个已发布的 AI 配置版本，然后使用服务间密钥调用 Agent。

## 4. 联系人信息怎样进入 Agent

Agent 不应从 Companies 页面 DOM 中“抓”联系人。页面结构会变化，且 DOM 抓取无法可靠证明数据权限和来源。

推荐流程：

1. 侧栏只提交当前 `company_id` 和 `contact_id`；
2. BFF 根据用户会话确认该联系人属于当前 workspace 且用户可访问；
3. BFF 从 Companies 后台读取联系人和公司快照；
4. BFF 将快照放入 Agent 的 `target_company` 与 `contact` 字段；
5. BFF 同时在 `integration_context` 中传递对应 ID，用于追踪，但这些内部 ID 不进入模型上下文。

如果 Companies 当前只有页面展示数据而没有后台读取接口，应先补一个受权限控制的 Companies 读取接口，不建议用前端爬取作为正式方案。

## 5. 输入来源与传输规则

| Agent 字段 | 数据来源 | 是否允许用户本次修改 | 传输规则 |
| --- | --- | --- | --- |
| `sender`、`sender_company`、`product` | 登录账户/我的资料 | 可进入资料页修改，生成页只确认 | BFF 按 `sender_profile_id` 读取已保存版本 |
| `target_company`、`contact` | Companies 后台 | 本次只允许补充备注，不覆盖主记录 | BFF 按 `company_id`、`contact_id` 读取快照 |
| `channel`、`stage`、`language` | 联系人侧栏 | 是 | 使用 Agent 枚举/有界字符串；前端标签由 BFF 映射 |
| `strategy_id` | 联系人侧栏 | 是 | 仅允许已发布的 P0 策略 ID |
| `agent_config_version_id`、`agent_config` | 后台 AI 配置 | 否 | BFF 锁定已发布不可变版本并解析快照 |
| `reference_materials` | 材料服务 | 选择材料，不能直接伪造内容 | BFF 校验 `material_ids` 后读取安全解析文本 |
| `user_instruction` | 联系人侧栏 | 是 | 最长 4,000 字；只控制语气、长度、强调和 CTA 偏好 |
| `interaction_history` | CRM/用户确认 | 可补充 | 只能传真实已发生记录，不把计划写成历史事实 |

所有请求和响应都使用 UTF-8 JSON。内部 ID 只能使用字母、数字、点、下划线、冒号和连字符，最长 128 字符。上传内容仍受文件数、类型、大小、页数和总字符数限制。

## 6. AI 配置如何真正影响生成

后台不是一个给客户看的“高级 Prompt 文本框”。管理员先编辑草稿配置，预览测试后发布；每次发布产生新的不可变 `agent_config_version_id`。P0 的配置快照包含：

- `tone_profile`：`calm_professional`、`concise_technical`、`warm_exploratory`；
- `length_preference`：`compact`、`balanced`；
- `cta_preference`：`relevance_question`、`resource_offer`、`scope_check`。

Agent 已把这三个字段放入受控写作策略，并规定：后台配置优先于用户冲突的风格要求，但不能覆盖事实、安全、阶段、发送准备度和强制抑制规则。响应会返回实际使用的 `strategy_id` 与 `agent_config_version_id`，便于草稿审计和问题回溯。

管理员的完整 Prompt、模型密钥和 provider 地址仍由服务端部署配置管理，不传到浏览器。

## 7. 接口融合（通俗解释）

“接口融合”不是把两个页面拼在一起，而是让 Companies 已有数据、AI 后台设置和 Agent 生成能力通过一条可追踪的数据链工作。

### P0 对外产品接口（由 BridgeX BFF 实现）

| 产品动作 | 建议 BFF 接口 | BFF 内部行为 |
| --- | --- | --- |
| 打开生成侧栏 | `GET /companies/{company_id}/contacts/{contact_id}/outreach/context` | 返回联系人、发件人、可用材料、策略与已发布配置摘要 |
| 生成前检查 | `POST .../outreach/preflight` | 解析可信资料后调用 Agent `/v1/outreach/preflight` |
| 生成并保存草稿 | `POST .../outreach/drafts` | 调用 Agent `/v1/outreach/generate`，随后写入 Draft Service |
| 编辑草稿 | `PATCH /outreach/drafts/{draft_id}` | 保存人工修改和版本，不再次调用 Agent |
| 人工确认 | `POST /outreach/drafts/{draft_id}/approve` | 记录确认人和时间；P0 仍不发送 |
| 上传材料 | `POST /outreach/materials` | 病毒/类型检查、文本解析、归属和审核状态由材料服务负责 |

当前 Agent 已提供内部 `/v1/outreach/preflight` 和 `/v1/outreach/generate`。草稿数据库、编辑、版本、确认和材料归属不应塞进无状态 Agent，需要由 BridgeX BFF/Draft/Material Service 实现。

### Agent 内部请求

完整虚构示例见 [`examples/companies-outreach-request.json`](examples/companies-outreach-request.json)。`integration_context` 如果出现就必须完整，材料 ID 必须与解析后的材料逐一对应；旧的独立调用不带该对象仍可继续使用。

## 8. 推荐实施顺序

1. **P0-A（本仓库已完成）**：可信引用契约、策略执行、发布配置快照、响应追踪、旧接口兼容和自动测试。
2. **P0-B（Companies 后台）**：联系人读取、发件人资料、材料服务和 AI 配置发布/读取接口。
3. **P0-C（BFF）**：workspace 鉴权、ID 解析、Agent 调用、统一错误和草稿持久化。
4. **P0-D（前端）**：联系人侧栏、资料/材料页、管理员 AI 配置页，接入预检查和草稿保存。
5. **联调验收**：至少覆盖无发件人资料、联系人冲突、无材料、错误材料归属、过期配置、低信息继续、明显不匹配抑制和重复提交。

## 9. 完成标准

- 普通用户看不到后台 AI 配置、模型密钥或内部 Prompt；
- 用户打开联系人侧栏时，Companies 数据和发件人身份自动预填且可确认；
- 选择的策略和已发布配置确实进入生成策略并在响应中可追踪；
- 资料必须经过 workspace 归属校验，不能只凭前端传来的文字或 ID 使用；
- 草稿可保存、编辑、留版本并人工确认；
- P0 没有任何自动发送路径；
- Agent 的旧独立 API 调用继续工作。
