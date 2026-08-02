# 技术方案

## 目标

Agent 接收发件人、我方公司/产品、目标公司、联系人、渠道、触达阶段、自然语言要求和可选文件，返回草稿、策略、事实依据、假设、信息缺口、冲突、风险和生成元数据。

## 主流程

```mermaid
flowchart LR
    A["结构化输入与文件"] --> B["校验与安全解析"]
    B --> C["角色、匹配、阶段与冲突分析"]
    C --> D["组装 R3.5 Prompt"]
    D --> E["一次 LLM 调用"]
    E --> F["Schema 与事实边界检查"]
    F --> G["草稿、依据与发送准备度"]
```

## 组件

- `schemas.py`：稳定请求与响应契约；
- `materials.py`：有界、内存内文件解析；
- `analysis.py`：联系人角色、公司—产品匹配、信息缺口、冲突和 CTA 路由；
- `prompt_builder.py`：最终 R3.5 Prompt 组装；
- `openai_compatible.py`：模型调用、JSON 解析、超时和重试；
- `service.py`：输出校验、事实边界、修复和强制抑制；
- `main.py`：FastAPI、认证、错误协议、Portal、日志和指标；
- `research.py`：可选目标公司公开来源预览。

## 同步设计

生成接口采用同步请求。当前一次生成只有一次主要 LLM 调用，返回时间在 API 超时预算内；同步接口更容易被现有系统调用，也避免为第一版引入任务队列和状态存储。若未来材料量或模型链路显著增加，再评估异步任务。

## Companies 集成与发件人身份

独立 Portal 没有用户账号体系，因此发件人资料由用户手动填写；它只用于开发验收。接入 Companies 后，浏览器只把当前公司、联系人、方案和材料 ID 交给 BridgeX BFF。BFF 必须先按登录用户和 workspace 鉴权，再从账户、Companies、材料服务和已发布 AI 配置中解析可信快照，然后使用服务间凭据调用 Agent。

这属于“从可信账户资料预填”，不是从目标公司网页识别个人身份。内部 ID 不进入模型上下文；草稿响应会保留实际使用的方案和 AI 配置版本，供 Draft Service 审计。完整边界和传输映射见 [`companies-integration.md`](companies-integration.md)。

## 安全设计

- 所有外部文字均为不可信上下文；
- 生产模式 fail closed；
- 上传类型、大小、页数、字符数和解析时间均有界；
- provider 原始错误不直接返回；
- 请求和响应正文不进入日志；
- `not_recommended` 强制清空收件人正文；
- 服务本身没有发送或账号控制能力。

## 可替换模型

LLM 通过 `LLMClient` 抽象封装。测试使用 `FakeLLM`，生产使用 OpenAI-compatible Chat Completions；更换模型不需要修改 API schema 或业务分析流程。
