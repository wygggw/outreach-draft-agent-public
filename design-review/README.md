# BridgeX Outreach Agent · 两套关键界面评审

本页用于公开评估本轮 P0 产品原型。图片只展示界面与流程设计，不包含真实系统凭据，也不代表 Companies、Contacts、草稿数据库或发送服务已经全部接通。

## 评审入口

- [在线体验 UI 评审页面](https://wygggw.github.io/outreach-draft-agent-public/design-review/)
- [下载 PDF 评审稿](bridgex-ui-design-review.pdf)

## 01 · 销售端：Companies 联系人触达工作台

面向普通销售 / BD 用户。用户在公司与联系人上下文中确认发送身份，选择渠道、阶段、语言和策略，补充本次资料，然后生成并人工审核草稿。

[点击查看 2× 高清原图](01-companies-outreach-workspace-2x.png)

![Companies 联系人触达工作台](01-companies-outreach-workspace-2x.png)

建议评审：

- 是否适合放在 Companies 选中联系人后的工作区；
- 自动预填、用户选择和人工确认的边界是否清楚；
- 资料上传、生成前检查和草稿审核是否完整；
- “保存草稿不等于发送”是否足够明确。

## 02 · 管理端：后台 AI 配置中心

面向 Workspace Admin / Platform Admin。管理员管理业务知识、可用证据、策略、渠道阶段、合规边界和模型发布版本，并在发布前运行不会真实发送的测试。

[点击查看 2× 高清原图](02-admin-ai-config-center-2x.png)

![后台 AI 配置中心](02-admin-ai-config-center-2x.png)

建议评审：

- 普通销售不可见、管理员可配置的权限边界是否合理；
- 企业知识、证据、策略、合规与模型发布是否需要继续拆分；
- 测试、发布和版本追踪是否符合实际管理流程；
- 是否还需要审批人、回滚记录或企业级配置继承。

## 原型边界

- P0 只生成、保存和人工确认草稿，不自动发送；
- 联系人与公司资料应由后台 API 按 ID 读取，不抓取网页画面；
- 发件人来自已登录 Workspace；
- 管理员配置发布后形成不可变版本，草稿保留版本追踪。

完整技术接入方案见 [`docs/companies-integration.md`](../docs/companies-integration.md)。
