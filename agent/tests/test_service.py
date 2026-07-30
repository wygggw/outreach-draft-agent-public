"""Service-layer invariant tests independent of HTTP."""

import json
from dataclasses import replace
from typing import cast

import pytest

from outreach_agent.analysis import analyze_request
from outreach_agent.llm import (
    InvalidLLMOutputError,
    LLMClient,
    LLMFact,
    LLMOutput,
    LLMRequest,
)
from outreach_agent.prompt_builder import PromptExperimentVariant
from outreach_agent.schemas import OutreachRequest
from outreach_agent.service import (
    INVALID_SOURCE_TRACE_REMOVED_WARNING,
    R33_INVALID_SOURCE_TRACE_REMOVED_WARNING,
    R33_REQUIRED_EVIDENCE_TRACE_WARNING,
    R35_CHINESE_NATURAL_USE_WARNING,
    R35_CHINESE_QUALIFIER_DEDUP_WARNING,
    R35_CONTACT_GREETING_REPAIR_WARNING,
    R35_CTA_SIGNOFF_ORDER_WARNING,
    R35_NATURAL_COMPANY_BRIDGE_REPAIR_WARNING,
    R35_PORTUGUESE_DETERMINISTIC_ROUTING_WARNING,
    R35_STANDARD_CAPACITY_BOUNDARY_WARNING,
    R35_SYNTHETIC_CLINICAL_ARTIFACT_CLEANUP_WARNING,
    OutreachService,
    _r33_readiness_recommendation,
    _r35_reengagement_context_precedes_offer,
)
from scripts.run_structural_evaluation import CASES_PATH, adapt_frozen_case


class StaticLLM:
    """Small test adapter for invalid provider output."""

    def __init__(self, output: LLMOutput) -> None:
        self.output = output

    async def generate(self, _request: LLMRequest) -> LLMOutput:
        return self.output


class SequenceLLM:
    """Return deterministic outputs in order for semantic-repair coverage."""

    def __init__(self, outputs: list[LLMOutput]) -> None:
        self.outputs = outputs
        self.calls = 0

    async def generate(self, _request: LLMRequest) -> LLMOutput:
        output = self.outputs[self.calls]
        self.calls += 1
        return output


def make_request(channel: str) -> OutreachRequest:
    return OutreachRequest.model_validate(
        {
            "channel": channel,
            "stage": "first_touch",
            "language": "English",
            "sender_company": {"name": "Sender"},
            "product": {"name": "Service", "proof_points": []},
            "target_company": {"name": "Target"},
            "contact": {"title": "Director"},
        }
    )


def make_mismatch_request(channel: str = "linkedin") -> OutreachRequest:
    return OutreachRequest.model_validate(
        {
            "channel": channel,
            "stage": "first_touch",
            "language": "English",
            "sender": {"name": "Noah", "title": "Partnerships Manager"},
            "sender_company": {"name": "BenchScale Insight"},
            "product": {
                "name": "BenchForm Screen",
                "description": "Research-use-only early research formulation screening.",
                "limitations": ["Not designed for GMP manufacturing."],
                "proof_points": ["Designed only for early research screening."],
            },
            "target_company": {
                "name": "GulfVantage",
                "description": "A GMP clinical and commercial manufacturing company.",
            },
            "contact": {
                "name": "Sara",
                "title": "Chief Executive Officer",
                "current_company": "GulfVantage",
            },
        }
    )


def frozen_request(
    case_id: str,
    *,
    include_profile_snapshot: bool = False,
) -> OutreachRequest:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == case_id)
    return adapt_frozen_case(
        case,
        include_profile_snapshot=include_profile_snapshot,
    )


def test_r34_repairs_public_signal_participant_cta_to_interest_cta() -> None:
    request = frozen_request("OD-EVAL-006")
    bad_cta = "还有哪些同事需要参与这次讨论？"
    output = LLMOutput(
        subject=None,
        body=(
            "李雯，您好！\n\n"
            "我是启衡生物的周岚。您曾在公开线上研讨会中询问低样品量条件下"
            "如何观察早期聚集趋势。\n\n"
            "MicroSight Early Aggregation Screen 可在低至 25 µL 条件下运行，"
            "并提供同日趋势报告。\n\n"
            f"{bad_cta}"
        ),
        angle="Low-volume aggregation trend method",
        value_sentence="用较低样品量观察早期聚集趋势。",
        rationale="Uses the supplied public question and product proof.",
        cta=bad_cta,
        facts_used=(
            LLMFact(
                fact="可在低至 25 µL 的样品体积下运行，并提供同日趋势报告",
                source_field="product.proof_points[0]",
            ),
        ),
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R34,
    )

    normalized = service._normalize_r33_output(
        request,
        analyze_request(request),
        output,
    )

    assert normalized.cta == "如果我整理一份两页方法说明，您是否有兴趣看看？"
    assert normalized.cta in normalized.body
    assert any("explicit interaction commitment" in item for item in normalized.warnings)


def test_r34_removes_internal_interaction_explanations_from_recipient_copy() -> None:
    request = frozen_request("OD-EVAL-006")
    cta = "如果我整理一份两页方法说明，您是否有兴趣看看？"
    output = LLMOutput(
        subject=None,
        body=(
            "李雯，您好！\n\n"
            "我是启衡生物的周岚。您曾在公开线上研讨会中询问低样品量条件下"
            "如何观察早期聚集趋势；我们尚未进行过一对一交流。\n\n"
            "MicroSight Early Aggregation Screen 可在低至 25 µL 条件下运行。\n\n"
            f"{cta}"
        ),
        angle="Low-volume aggregation trend method",
        value_sentence="用较低样品量观察早期聚集趋势。",
        rationale="Uses the supplied public question and product proof.",
        cta=cta,
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R34,
    )

    normalized = service._normalize_r33_output(
        request,
        analyze_request(request),
        output,
    )

    assert "公开线上研讨会" in normalized.body
    assert "尚未进行过一对一交流" not in normalized.body
    assert any("no-private-interaction" in item for item in normalized.warnings)

    concessive_output = replace(
        output,
        body=(
            "李雯，您好！\n\n"
            "看到您在线上研讨会中问到低样品量条件下的早期聚集趋势，"
            "虽然当时没有进行一对一交流，但考虑到贵司聚焦早期抗体研发，"
            "我想就这个问题跟进。\n\n"
            "MicroSight Early Aggregation Screen 可用于早期方法可行性评估。\n\n"
            f"{cta}"
        ),
    )
    concessive_normalized = service._normalize_r33_output(
        request,
        analyze_request(request),
        concessive_output,
    )

    assert "虽然当时" not in concessive_normalized.body
    assert "。，" not in concessive_normalized.body
    assert (
        "早期聚集趋势，考虑到贵司聚焦早期抗体研发"
        in concessive_normalized.body
    )

    despite_output = replace(
        output,
        body=(
            "李雯，您好！\n\n"
            "看到您在线上研讨会中问到低样品量条件下的早期聚集趋势；"
            "尽管双方没有进行私下一对一交流，结合贵司对早期抗体研发的专注，"
            "我想就这个问题跟进。\n\n"
            "MicroSight Early Aggregation Screen 可用于早期方法可行性评估。\n\n"
            f"{cta}"
        ),
    )
    despite_normalized = service._normalize_r33_output(
        request,
        analyze_request(request),
        despite_output,
    )

    assert "尽管双方" not in despite_normalized.body
    assert "；，" not in despite_normalized.body
    assert "趋势，结合贵司" in despite_normalized.body

    residual_output = replace(
        output,
        body=(
            "李雯，您好！\n\n"
            "您曾在线上研讨会中问到低样品量条件下的早期聚集趋势。"
            "虽然我们还没有进行一对一交流，但这个方法问题值得跟进。\n\n"
            "MicroSight Early Aggregation Screen 可用于早期方法可行性评估。\n\n"
            f"{cta}"
        ),
    )
    residual_normalized = service._normalize_r33_output(
        request,
        analyze_request(request),
        residual_output,
    )

    assert "虽然我们还" not in residual_normalized.body
    assert "。但" not in residual_normalized.body
    assert "这个方法问题值得跟进" in residual_normalized.body

    portuguese_output = replace(
        output,
        body=(
            "Olá, Rafael,\n\n"
            "Esse contexto motivou o contato sobre o tema, sem pressupor que exista "
            "uma iniciativa em andamento ou que ele esteja sob sua responsabilidade.\n\n"
            f"{cta}"
        ),
    )
    portuguese_normalized = service._normalize_r33_output(
        request,
        analyze_request(request),
        portuguese_output,
    )

    assert "Esse contexto motivou o contato sobre o tema." in portuguese_normalized.body
    assert "sem pressupor" not in portuguese_normalized.body
    assert any("uncertainty disclaimer" in item for item in portuguese_normalized.warnings)

    role_gap_output = replace(
        output,
        body=(
            "Olá, Rafael,\n\n"
            "O contexto da Aurora Células é a razão deste contato sobre o tema. "
            "Como não tenho informações sobre sua função ou suas responsabilidades "
            "na empresa, gostaria apenas de confirmar o direcionamento adequado.\n\n"
            "Você é a pessoa certa para tratar do tema?"
        ),
        cta="Você é a pessoa certa para tratar do tema?",
    )
    role_gap_normalized = service._normalize_r33_output(
        request,
        analyze_request(request),
        role_gap_output,
    )

    assert "O contexto da Aurora Células é a razão deste contato sobre o tema." in (
        role_gap_normalized.body
    )
    assert "não tenho informações" not in role_gap_normalized.body
    assert "Você é a pessoa certa" in role_gap_normalized.body
    assert any("uncertainty disclaimer" in item for item in role_gap_normalized.warnings)


def test_r34_material_request_is_not_misclassified_as_agreed_review() -> None:
    request = frozen_request("OD-EVAL-012")
    analysis = analyze_request(request)
    bad_cta = "Would you like me to send the laboratory coverage map?"
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Amir,\n\n"
            "Following up with the requested map of laboratory coverage for "
            "BioLink Alliance Mapper.\n\n"
            f"{bad_cta}"
        ),
        angle="Requested coverage map",
        value_sentence="A coverage map for alliance review.",
        rationale="Continues the documented request.",
        cta=bad_cta,
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R34,
    )

    normalized = service._normalize_r33_output(request, analysis, output)

    assert analysis.commitment_level.value == "material_requested"
    assert normalized.cta.startswith("Would you prefer the map of laboratory coverage")
    assert "15-minute review call next week" in normalized.cta


def test_r35_material_request_does_not_escalate_to_an_unagreed_call() -> None:
    request = frozen_request("OD-EVAL-012")
    analysis = analyze_request(request)
    call_cta = (
        "Would you prefer the map of laboratory coverage here, or in a "
        "15-minute review call next week?"
    )
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Amir,\n\n"
            "As requested, I’m following up with the laboratory coverage map; "
            "we did not set a meeting time.\n\n"
            f"{call_cta}\n\nBest,\nMei"
        ),
        angle="Requested coverage map",
        value_sentence="A coverage map for alliance review.",
        rationale="Continues the documented request.",
        cta=call_cta,
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35C,
    )._normalize_r33_output(request, analysis, output)

    assert normalized.cta == (
        "Would you prefer the map of laboratory coverage here or by email?"
    )
    assert normalized.cta in normalized.body
    assert "review call" not in normalized.body
    assert "did not set a meeting time" not in normalized.body

    alternate = replace(
        output,
        body=output.body.replace(
            "we did not set a meeting time",
            "we hadn’t agreed a meeting time",
        ),
    )
    alternate_normalized = OutreachService(
        cast(LLMClient, StaticLLM(alternate)),
        prompt_variant=PromptExperimentVariant.R35C,
    )._normalize_r33_output(request, analysis, alternate)

    assert "hadn’t agreed a meeting time" not in alternate_normalized.body


def test_r34_repairs_unknown_role_first_touch_meeting_to_routing_cta() -> None:
    request = frozen_request("OD-EVAL-011")
    bad_cta = "Podemos agendar uma reunião de 20 minutos na próxima semana?"
    output = LLMOutput(
        subject="Transferência de Ensaio",
        body=(
            "Olá Rafael,\n\n"
            "Sou Camila Torres, da Lusitânia Bioanalytics. "
            "O Assay Transfer Readiness Review avalia documentação, lacunas e "
            "dependências de transferência.\n\n"
            f"{bad_cta}\n\n"
            "Atenciosamente,\nCamila"
        ),
        angle="Assay transfer readiness",
        value_sentence="Avaliação de prontidão de transferência.",
        rationale="Uses only supplied offering evidence.",
        cta=bad_cta,
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R34,
    )

    normalized = service._normalize_r33_output(
        request,
        analyze_request(request),
        output,
    )

    assert normalized.cta == (
        "Você é a pessoa certa para tratar do tema "
        "Assay Transfer Review?"
    )
    assert normalized.cta in normalized.body


def test_r35_repairs_known_role_cta_to_recipient_led_interest_question() -> None:
    request = frozen_request("OD-EVAL-006")
    bad_cta = "围绕微量聚集分析包的简短说明，对您是否有帮助？"
    output = LLMOutput(
        subject=None,
        body=(
            "李雯博士，您好！\n\n"
            "我是澄析生物的应用科学家周宁。我们提供微量聚集分析包。\n\n"
            f"{bad_cta}"
        ),
        angle="Low-volume aggregation method",
        value_sentence="用于研究阶段的方法评估。",
        rationale="Uses the supplied public question.",
        cta=bad_cta,
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )

    normalized = service._normalize_r33_output(
        request,
        analyze_request(request),
        output,
    )

    assert normalized.cta.startswith("您是否有兴趣")
    assert "两页方法说明" in normalized.cta
    assert normalized.cta in normalized.body


def test_r35_repairs_recipient_led_but_generic_chinese_cta() -> None:
    request = frozen_request("OD-EVAL-006")
    bad_cta = "您是否有兴趣进一步了解？"
    output = LLMOutput(
        subject=None,
        body=(
            "李雯博士，您好！\n\n"
            "我是澄析生物的周宁。您在公开线上研讨会中问到低样品量条件下"
            "如何观察早期聚集趋势。\n\n"
            "我们用于研究用途蛋白聚集方法开发的微量聚集分析包，可用于"
            "围绕这一样品限制开展方法可行性评估。\n\n"
            f"{bad_cta}"
        ),
        angle="Low-volume aggregation method",
        value_sentence="用于研究阶段的方法评估。",
        rationale="Uses the supplied public question.",
        cta=bad_cta,
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert normalized.cta == (
        "您是否有兴趣看看一份关于微量聚集分析包的两页方法说明？"
    )
    assert normalized.cta in normalized.body
    assert "进一步了解" not in normalized.body


def test_r35_repairs_unidiomatic_chinese_willingness_cta() -> None:
    request = frozen_request("OD-EVAL-006")
    bad_cta = "您是否愿意我发您一份两页的方法说明，供您了解这一评估思路？"
    output = LLMOutput(
        subject=None,
        body=(
            "李雯博士，您好！\n\n"
            "我是澄析生物的周宁。我们的研究用途蛋白聚集方法方案"
            "“微量聚集分析包”适用于早期方法可行性评估。\n\n"
            f"{bad_cta}"
        ),
        angle="Low-volume aggregation method",
        value_sentence="用于研究阶段的方法评估。",
        rationale="Uses the supplied public question.",
        cta=bad_cta,
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert normalized.cta.startswith("您是否有兴趣")
    assert normalized.cta in normalized.body
    assert "是否愿意我" not in normalized.body


def test_r35_keeps_one_chinese_research_use_boundary_near_the_offer() -> None:
    request = frozen_request("OD-EVAL-006")
    cta = "您是否有兴趣先看一份围绕这一问题的两页方法说明？"
    output = LLMOutput(
        subject=None,
        body=(
            "李雯博士，您好！\n\n"
            "我是澄析生物的周宁。我们提供研究用途的蛋白聚集分析方法开发支持。\n\n"
            "您在公开线上研讨会中问到低样品量条件下如何观察早期聚集趋势。"
            "这让我想到我们用于研究用途的蛋白聚集方法开发方案——微量聚集"
            "分析包。\n\n"
            "它适用于研究用途的早期方法可行性评估。"
            f"{cta}"
        ),
        angle="Low-volume aggregation method",
        value_sentence="用于研究阶段的方法评估。",
        rationale="Uses the supplied public question.",
        cta=cta,
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert normalized.body.count("研究用途") == 1
    assert "我们提供蛋白聚集分析方法开发支持" in normalized.body
    assert "它适用于早期方法可行性评估" in normalized.body
    assert R35_CHINESE_QUALIFIER_DEDUP_WARNING in normalized.warnings


def test_r35_naturalizes_literal_chinese_product_use_wording() -> None:
    request = frozen_request("OD-EVAL-006")
    cta = "您是否有兴趣让我整理并发送一份两页的方法说明？"
    output = LLMOutput(
        subject=None,
        body=(
            "李雯博士，您好！\n\n"
            "您在公开线上研讨会中问到，低样品量条件下如何观察早期聚集趋势。\n\n"
            "我们的微量聚集分析包可用于研究用途的早期方法可行性评估，"
            "或可为这一问题提供方法层面的参考。\n\n"
            f"{cta}"
        ),
        angle="Low-volume aggregation method",
        value_sentence="用于研究阶段的方法评估。",
        rationale="Uses the supplied public question.",
        cta=cta,
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "问到，" not in normalized.body
    assert "微量聚集分析包面向研究用途，可用于早期方法可行性评估" in (
        normalized.body
    )
    assert "，也可为这一问题" in normalized.body
    assert R35_CHINESE_NATURAL_USE_WARNING in normalized.warnings

    alternate = replace(
        output,
        body=output.body.replace(
            "可用于研究用途的",
            "可用于面向研究用途的",
        ),
    )
    alternate_normalized = OutreachService(
        cast(LLMClient, StaticLLM(alternate)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), alternate)

    assert "可用于面向研究用途的" not in alternate_normalized.body
    assert "微量聚集分析包面向研究用途，可用于早期方法可行性评估" in (
        alternate_normalized.body
    )


def test_r35_moves_cta_before_accidentally_preceding_sender_signoff() -> None:
    request = frozen_request("OD-EVAL-006")
    cta = "您是否有兴趣让我在这里发一份两页的方法说明？"
    output = LLMOutput(
        subject=None,
        body=(
            "李雯博士，您好！\n\n"
            "我是澄析生物的应用科学家周宁。您在线上研讨会中问到低样品量下"
            "如何观察早期聚集趋势。\n\n"
            "我们的微量聚集分析包面向研究用途，可用于早期方法可行性评估。\n\n"
            f"周宁\n{cta}"
        ),
        angle="Low-volume aggregation method",
        value_sentence="用于研究阶段的方法评估。",
        rationale="Uses the supplied public question.",
        cta=cta,
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35C,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert f"{cta}\n\n周宁" in normalized.body
    assert f"周宁\n{cta}" not in normalized.body
    assert R35_CTA_SIGNOFF_ORDER_WARNING in normalized.warnings


def test_r35_removes_synthetic_clinical_marker_from_recipient_copy() -> None:
    request = frozen_request("OD-EVAL-009")
    cta = "Would you be open to a brief review of the planned sample movements?"
    output = LLMOutput(
        subject="Synthetic Phase II logistics",
        body=(
            "Hi Martin,\n\n"
            "Alpenglow plans three synthetic Phase II study sites in Switzerland and "
            "France with temperature-controlled sample movements.\n\n"
            "Our monitored cold-chain packaging offering, the CR-96 Shipper, provides "
            "a shipment temperature record.\n\n"
            f"{cta}"
        ),
        angle="Synthetic Phase II logistics",
        rationale="Uses the supplied study-site plan.",
        cta=cta,
        value_sentence="Supports a synthetic Phase II workflow review.",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "synthetic Phase II" not in normalized.body
    assert normalized.subject == "Phase II logistics"
    assert R35_SYNTHETIC_CLINICAL_ARTIFACT_CLEANUP_WARNING in normalized.warnings


def test_r35_simplifies_sparse_portuguese_bridge_and_research_scope() -> None:
    request = frozen_request("OD-EVAL-011")
    cta = (
        "Você é a pessoa certa para tratar desse tema e, caso não seja, poderia "
        "indicar o colega responsável?"
    )
    output = LLMOutput(
        subject="Transferência de ensaios",
        body=(
            "Olá, Rafael,\n\n"
            "Sou Camila Torres. O foco da Aurora Células em terapia celular em estágio "
            "inicial motivou meu contato sobre transferência de ensaios.\n\n"
            "Na VectorBridge Services, oferecemos o Assay Transfer Review, nosso apoio "
            "à transferência de ensaios de terapia celular em contexto de pesquisa. "
            "Esse escopo se conecta ao mesmo campo científico, mantendo-se restrito a "
            "atividades de pesquisa.\n\n"
            f"{cta}"
        ),
        angle="Transferência de ensaios",
        rationale="Uses only the supplied sparse company context.",
        cta=cta,
        value_sentence=(
            "Assay Transfer Review apoia transferência de ensaios em contexto de pesquisa."
        ),
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "estágio inicial" not in normalized.body
    assert normalized.body.casefold().count("pesquisa") == 1
    assert "Esse escopo" not in normalized.body
    assert R35_PORTUGUESE_DETERMINISTIC_ROUTING_WARNING in normalized.warnings


def test_r35_simplifies_sparse_portuguese_comma_and_support_sentence() -> None:
    request = frozen_request("OD-EVAL-011")
    cta = (
        "Você é a pessoa certa para tratar do Assay Transfer Review e, caso não "
        "seja, poderia indicar o colega responsável?"
    )
    output = LLMOutput(
        subject="Transferência de ensaios",
        body=(
            "Olá, Rafael,\n\n"
            "Sou Camila Torres, gerente de desenvolvimento de negócios da VectorBridge "
            "Services. Nossa oferta de apoio à transferência de ensaios de terapia "
            "celular voltado à pesquisa, Assay Transfer Review, é o tema do contato.\n\n"
            "Dado o foco da Aurora Células em terapia celular em estágio inicial, achei "
            "apropriado verificar quem acompanha esse assunto. O apoio da VectorBridge "
            "é voltado à pesquisa; por isso, prefiro confirmar o contato adequado antes "
            "de apresentar detalhes.\n\n"
            f"{cta}"
        ),
        angle="Transferência de ensaios",
        rationale="Uses the supplied activity and routes the sparse case.",
        cta=cta,
        value_sentence=(
            "Assay Transfer Review apoia transferência de ensaios em contexto de pesquisa."
        ),
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "estágio inicial" not in normalized.body
    assert normalized.body.casefold().count("pesquisa") == 1
    assert "O apoio da VectorBridge" not in normalized.body
    assert R35_PORTUGUESE_DETERMINISTIC_ROUTING_WARNING in normalized.warnings


def test_r35_simplifies_sparse_portuguese_company_stage_and_stiff_offer() -> None:
    request = frozen_request("OD-EVAL-011")
    cta = (
        "Você é a pessoa certa para tratar desse tema e, caso não seja, poderia "
        "me indicar a pessoa mais adequada?"
    )
    output = LLMOutput(
        subject="Transferência de ensaios",
        body=(
            "Olá, Rafael,\n\n"
            "Sou Camila Torres, da VectorBridge Services, empresa que oferece suporte "
            "à transferência de ensaios de terapia celular para pesquisa.\n\n"
            "Dado o foco da Aurora Células em terapia celular e o estágio inicial da "
            "empresa, esse tema motivou meu contato. A nossa Assay Transfer Review é "
            "uma revisão da VectorBridge Services voltada especificamente ao suporte "
            "à transferência de ensaios em contexto de pesquisa. O objetivo desta "
            "mensagem é apenas identificar com quem esse assunto deve ser tratado na "
            "sua empresa.\n\n"
            f"{cta}"
        ),
        angle="Transferência de ensaios",
        rationale="Uses supplied company activity and routes the sparse case.",
        cta=cta,
        value_sentence=(
            "Assay Transfer Review apoia transferência de ensaios em contexto de pesquisa."
        ),
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "estágio inicial da empresa" not in normalized.body
    assert (
        "Nossa oferta Assay Transfer Review apoia a revisão desse tema em contexto "
        "de pesquisa."
    ) in normalized.body
    assert "é uma revisão da VectorBridge Services" not in normalized.body
    assert R35_PORTUGUESE_DETERMINISTIC_ROUTING_WARNING in normalized.warnings


def test_r35_keeps_only_one_sparse_portuguese_research_scope_qualifier() -> None:
    request = frozen_request("OD-EVAL-011")
    cta = (
        "Você é a pessoa certa para tratar do Assay Transfer Review e, caso não "
        "seja, poderia indicar o colega responsável por esse tema?"
    )
    output = LLMOutput(
        subject="Transferência de ensaios",
        body=(
            "Olá, Rafael,\n\n"
            "Sou Camila Torres, da VectorBridge Services, que oferece apoio à "
            "transferência de ensaios de terapia celular voltados à pesquisa.\n\n"
            "Dado o foco da Aurora Células em terapia celular, esse contexto motivou "
            "meu contato sobre transferência de ensaios para pesquisa. Nossa oferta "
            "de revisão nesse campo, Assay Transfer Review, apoia esse trabalho.\n\n"
            f"{cta}"
        ),
        angle="Transferência de ensaios",
        rationale="Uses supplied company activity and routes the sparse case.",
        cta=cta,
        value_sentence="Assay Transfer Review apoia a transferência de ensaios.",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert normalized.body.casefold().count("pesquisa") == 1
    assert "transferência de ensaios para pesquisa" not in normalized.body
    assert R35_PORTUGUESE_DETERMINISTIC_ROUTING_WARNING in normalized.warnings


def test_r35_removes_sparse_portuguese_database_appositive() -> None:
    request = frozen_request("OD-EVAL-011")
    cta = (
        "Você é a pessoa certa para tratar do Assay Transfer Review e, se não, "
        "poderia me indicar o colega responsável?"
    )
    output = LLMOutput(
        subject="Transferência de ensaios",
        body=(
            "Olá, Rafael,\n\n"
            "Sou Camila Torres, da VectorBridge Services, que oferece suporte à "
            "transferência de ensaios de terapia celular em contexto de pesquisa.\n\n"
            "Considerando o foco da Aurora Células, uma empresa brasileira, em "
            "terapia celular, achei pertinente entrar em contato sobre esse tema. "
            "Nossa oferta nessa área, o Assay Transfer Review, consiste em suporte "
            "para transferência de ensaios.\n\n"
            f"{cta}"
        ),
        angle="Transferência de ensaios",
        rationale="Uses supplied company activity and routes the sparse case.",
        cta=cta,
        value_sentence="Assay Transfer Review apoia a transferência de ensaios.",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "uma empresa brasileira" not in normalized.body
    assert "Considerando o foco da Aurora Células em terapia celular" in normalized.body
    assert R35_PORTUGUESE_DETERMINISTIC_ROUTING_WARNING in normalized.warnings


def test_r35_naturalizes_portuguese_research_grade_and_country_descriptor() -> None:
    request = frozen_request("OD-EVAL-011")
    cta = (
        "Você é a pessoa certa para o tema Assay Transfer Review e, caso não "
        "seja, poderia me indicar o colega adequado?"
    )
    output = LLMOutput(
        subject="Transferência de ensaios",
        body=(
            "Olá, Rafael,\n\n"
            "Sou Camila Torres, da VectorBridge Services, que oferece suporte em grau "
            "de pesquisa para transferência de ensaios de terapia celular.\n\n"
            "Dado o foco da Aurora Células em terapia celular e sua atuação no Brasil "
            "como empresa, achei pertinente entrar em contato sobre esse tema. Nossa "
            "oferta nesse escopo, o Assay Transfer Review, trata especificamente do "
            "suporte à transferência de ensaios para pesquisa.\n\n"
            f"{cta}"
        ),
        angle="Transferência de ensaios",
        rationale="Uses supplied company activity and routes the sparse case.",
        cta=cta,
        value_sentence="Assay Transfer Review apoia a transferência de ensaios.",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "em grau de pesquisa" not in normalized.body
    assert "atuação no Brasil como empresa" not in normalized.body
    assert (
        "Nossa oferta Assay Transfer Review apoia a revisão desse tema em contexto "
        "de pesquisa."
        in normalized.body
    )
    assert normalized.body.casefold().count("pesquisa") == 1
    assert R35_PORTUGUESE_DETERMINISTIC_ROUTING_WARNING in normalized.warnings


def test_r35_removes_incomplete_portuguese_activity_sentence() -> None:
    request = frozen_request("OD-EVAL-011")
    cta = (
        "Você é a pessoa certa para tratar do Assay Transfer Review na Aurora "
        "Células e, caso não seja, poderia indicar o colega responsável?"
    )
    output = LLMOutput(
        subject="Transferência de ensaios",
        body=(
            "Olá, Rafael,\n\n"
            "Meu nome é Camila Torres, da VectorBridge Services. Considerando o foco "
            "da Aurora Células em terapia celular, esse tema motivou meu contato.\n\n"
            "Nossa oferta de suporte à transferência de ensaios de terapia celular "
            "para pesquisa, Assay Transfer Review, concentra-se na revisão desse "
            "processo. A VectorBridge Services oferece esse suporte especificamente "
            "para atividades.\n\n"
            f"{cta}"
        ),
        angle="Transferência de ensaios",
        rationale="Uses supplied company activity and routes the sparse case.",
        cta=cta,
        value_sentence="Assay Transfer Review apoia a transferência de ensaios.",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "especificamente para atividades" not in normalized.body
    assert "Assay Transfer Review" in normalized.body
    assert normalized.body.casefold().count("pesquisa") == 1
    assert R35_PORTUGUESE_DETERMINISTIC_ROUTING_WARNING in normalized.warnings


def test_r35_removes_repeated_portuguese_demonstrative_research_context() -> None:
    request = frozen_request("OD-EVAL-011")
    cta = (
        "Você é a pessoa certa para tratar desse tema e, caso não seja, poderia "
        "me indicar o colega responsável?"
    )
    output = LLMOutput(
        subject="Transferência de ensaios",
        body=(
            "Olá, Rafael,\n\n"
            "A VectorBridge Services oferece suporte à transferência de ensaios de "
            "terapia celular para pesquisa.\n\n"
            "Considerando o foco da Aurora Células em terapia celular, esse tema "
            "motivou meu contato. Nossa oferta de suporte à transferência de ensaios "
            "nesse contexto de pesquisa, chamada Assay Transfer Review, é o assunto "
            "específico sobre o qual escrevo.\n\n"
            f"{cta}"
        ),
        angle="Transferência de ensaios",
        rationale="Uses supplied company activity and routes the sparse case.",
        cta=cta,
        value_sentence="Assay Transfer Review apoia a transferência de ensaios.",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "nesse contexto de pesquisa" not in normalized.body
    assert normalized.body.casefold().count("pesquisa") == 1
    assert "Assay Transfer Review" in normalized.body
    assert R35_PORTUGUESE_DETERMINISTIC_ROUTING_WARNING in normalized.warnings


def test_r35_qualifies_german_standard_capacity_as_not_reserved() -> None:
    request = frozen_request("OD-EVAL-013")
    cta = (
        "Wären Sie offen, mir die maßgeblichen Qualifizierungskriterien zu nennen?"
    )
    output = LLMOutput(
        subject="Qualifizierung für Pilot-Suite",
        body=(
            "Guten Tag Herr Adler,\n\n"
            "Der RheinPak SU Bag wird an einem nach ISO 13485 zertifizierten Standort "
            "hergestellt. Als Standardkapazität sind 4.000 Einheiten pro Monat "
            "angegeben.\n\n"
            f"{cta}\n\nFreundliche Grüße\nEva König"
        ),
        angle="Sachliche Qualifizierungsprüfung",
        rationale="Uses supplied quality and capacity evidence.",
        cta=cta,
        value_sentence="Die Nachweise unterstützen eine erste Lieferantenprüfung.",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert (
        "Diese Standardkapazität ist keine für Bergwald Bioprocess reservierte Menge."
        in normalized.body
    )
    assert R35_STANDARD_CAPACITY_BOUNDARY_WARNING in normalized.warnings


def test_r35_uses_stable_portuguese_copy_for_unknown_proof_sparse_route() -> None:
    request = frozen_request("OD-EVAL-011")
    cta = (
        "Você é a pessoa certa para tratar do Assay Transfer Review e, caso não "
        "seja, poderia indicar o colega responsável?"
    )
    output = LLMOutput(
        subject="Transferência de ensaios",
        body=(
            "Olá, Rafael,\n\n"
            "Considerando o foco da Aurora Células em terapia celular, sua atuação "
            "no Brasil e sua fase empresarial inicial, entrei em contato. A oferta "
            "Assay Transfer Review trata desse tema para pesquisa.\n\n"
            f"{cta}"
        ),
        angle="Transferência de ensaios",
        rationale="Uses supplied company activity and routes the sparse case.",
        cta=cta,
        value_sentence="Assay Transfer Review apoia a transferência de ensaios.",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "Brasil" not in normalized.body
    assert "fase empresarial" not in normalized.body
    assert "Considerando o foco da Aurora Células em terapia celular" in normalized.body
    assert (
        "Nossa oferta Assay Transfer Review apoia a revisão desse tema em contexto "
        "de pesquisa."
    ) in normalized.body
    assert normalized.body.casefold().count("pesquisa") == 1
    assert R35_PORTUGUESE_DETERMINISTIC_ROUTING_WARNING in normalized.warnings


def test_r35_repairs_unknown_role_cta_to_two_path_recipient_routing() -> None:
    request = frozen_request("OD-EVAL-011")
    bad_cta = (
        "Você estaria aberto a confirmar se é a pessoa certa para tratar de "
        "Assay Transfer Review ou poderia indicar o colega mais adequado?"
    )
    output = LLMOutput(
        subject="Transferência de ensaios",
        body=(
            "Olá, Rafael,\n\n"
            "Sou Camila Torres, da VectorBridge Services. Nossa oferta de suporte "
            "à transferência de ensaios é o Assay Transfer Review.\n\n"
            f"{bad_cta}"
        ),
        angle="Assay transfer routing",
        value_sentence="Suporte à transferência de ensaios.",
        rationale="Uses supplied company and offer evidence.",
        cta=bad_cta,
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )

    normalized = service._normalize_r33_output(
        request,
        analyze_request(request),
        output,
    )

    assert normalized.cta.startswith("Você é a pessoa certa")
    assert "poderia indicar o colega mais adequado" in normalized.cta
    assert normalized.cta in normalized.body


def test_r35_preserves_a_profile_bridge_only_when_profile_content_is_supplied() -> None:
    request = frozen_request("OD-EVAL-003", include_profile_snapshot=True)
    cta = "Would you be interested in a short overview of APAC Sample Lane?"
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Evan,\n\n"
            "I saw your LinkedIn profile. Your partnerships remit and Redwood's "
            "Singapore hub are why I thought regional sample logistics might be a "
            "relevant topic.\n\n"
            "Our APAC research-sample logistics service, APAC Sample Lane, covers "
            "Singapore, South Korea, and Australia.\n\n"
            f"{cta}"
        ),
        angle="APAC sample logistics",
        value_sentence="Regional coverage for a partnership-fit review.",
        rationale="Uses supplied compliant profile and company evidence.",
        cta=cta,
    )

    r35 = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)
    r34 = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R34,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "I saw your LinkedIn profile." in r35.body
    assert "I saw your LinkedIn profile." not in r34.body


def test_r35_repairs_abstract_alignment_cta_to_a_concrete_interest_question() -> None:
    request = frozen_request("OD-EVAL-003", include_profile_snapshot=True)
    bad_cta = (
        "Would you be interested in exploring whether that coverage aligns "
        "with your partnership priorities?"
    )
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Evan,\n\n"
            "I’m Jon Bell at OrbitLane Clinical Logistics. Our regional "
            "research-sample logistics service, APAC Sample Lane, covers "
            "Singapore, South Korea, and Australia.\n\n"
            f"{bad_cta}"
        ),
        angle="APAC sample logistics",
        value_sentence="Regional coverage for a partnership-fit review.",
        rationale="Uses supplied company and product evidence.",
        cta=bad_cta,
    )
    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert normalized.cta == (
        "Would you be interested in exploring APAC Sample Lane as a "
        "partnership option?"
    )
    assert normalized.cta in normalized.body


def test_r35_repairs_stacked_hedge_cta_to_one_direct_interest_question() -> None:
    request = frozen_request("OD-EVAL-003", include_profile_snapshot=True)
    bad_cta = (
        "Would you be open to considering whether that coverage fits a regional "
        "logistics partnership?"
    )
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Evan,\n\n"
            "I’m Jon Bell at OrbitLane Clinical Logistics. Redwood Trial Services’ "
            "Singapore hub makes regional sample-logistics coverage a timely topic.\n\n"
            "Our temperature-controlled logistics service, APAC Sample Lane, covers "
            "Singapore, South Korea, and Australia through audited partners.\n\n"
            f"{bad_cta}"
        ),
        angle="Regional logistics partnership",
        rationale="Uses the supplied Singapore hub and APAC coverage.",
        cta=bad_cta,
        value_sentence=(
            "APAC Sample Lane covers Singapore, South Korea, and Australia through "
            "audited partners."
        ),
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert normalized.cta == (
        "Would you be interested in exploring APAC Sample Lane as a "
        "partnership option?"
    )
    assert normalized.cta in normalized.body
    assert "open to considering whether" not in normalized.body


def test_r35_rewrites_abstract_complement_bridge_and_cta() -> None:
    request = frozen_request("OD-EVAL-003", include_profile_snapshot=True)
    bad_cta = (
        "Would you be open to exploring this coverage as a potential partnership "
        "complement?"
    )
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Evan,\n\n"
            "I’m Jon Bell at OrbitLane Clinical Logistics. Redwood Trial Services’ "
            "Singapore hub prompted me to reach out about a potential coverage "
            "complement.\n\n"
            "Our temperature-controlled research-sample logistics service, APAC Sample "
            "Lane, covers Singapore, South Korea, and Australia.\n\n"
            f"{bad_cta}"
        ),
        angle="Regional logistics partnership",
        rationale="Uses the supplied Singapore hub and APAC coverage.",
        cta=bad_cta,
        value_sentence="APAC Sample Lane covers three supplied markets.",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "how our regional coverage could complement the announced expansion" in (
        normalized.body
    )
    assert "potential coverage complement" not in normalized.body
    assert normalized.cta == (
        "Would you be interested in exploring APAC Sample Lane as a "
        "partnership option?"
    )
    assert "partnership complement" not in normalized.body


def test_r35_conflict_forces_direct_routing_even_with_database_role() -> None:
    request = frozen_request("OD-EVAL-004", include_profile_snapshot=True)
    analysis = analyze_request(request)
    assert analysis.contact_role.value == "supply_chain"
    assert analysis.conflicts
    bad_cta = (
        "Would you be open to confirming whether you are the right person for "
        "FlexPath Assembly and, if not, pointing me to the appropriate contact?"
    )
    output = LLMOutput(
        subject="Supplier qualification",
        body=(
            "Hi Marcus,\n\n"
            "I’m Aisha Rahman at ClearSpan Biologics Supply. Our single-use "
            "fluid-path assembly, FlexPath Assembly, is manufactured under an "
            "ISO 9001-certified quality system.\n\n"
            f"{bad_cta}"
        ),
        angle="Safe supplier routing",
        value_sentence="A bounded quality-system qualification point.",
        rationale="The supplied identity sources conflict.",
        cta=bad_cta,
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analysis, output)

    assert normalized.cta == (
        "Are you the right person for FlexPath Assembly, or could you point me "
        "to the appropriate contact?"
    )
    assert "Would you be open to confirming" not in normalized.body


def test_r35_repairs_vague_research_use_cta_to_named_technical_topic() -> None:
    request = frozen_request("OD-EVAL-010")
    bad_cta = "Would you be open to a short technical exchange about this research use?"
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Dr. Patel,\n\n"
            "I’m Ravi Menon at QuantaFold Analytics. Given Lattice Protein Design’s "
            "preclinical protein-engineering focus, relative stability comparisons "
            "may be worth assessing.\n\n"
            "Our research-use protein stability screen, FoldTrace Screen, compares "
            "relative thermal-stability profiles across small sample sets.\n\n"
            f"{bad_cta}"
        ),
        angle="Research-use stability comparison",
        value_sentence="A bounded comparison for small research sample sets.",
        rationale="Uses supplied target and product context.",
        cta=bad_cta,
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert normalized.cta == (
        "Would you be interested in a short technical exchange about FoldTrace Screen?"
    )
    assert normalized.cta in normalized.body


def test_r35_restores_exact_required_trace_when_body_contains_target_fact() -> None:
    request = frozen_request("OD-EVAL-010")
    cta = "Would you be interested in details on using FoldTrace Screen?"
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Dr. Patel,\n\n"
            "I’m Ravi Menon at QuantaFold Analytics. Given Lattice Protein Design’s "
            "focus on preclinical protein engineering, relative stability comparisons "
            "may be relevant.\n\n"
            "Our FoldTrace Screen compares relative thermal-stability profiles across "
            "small research sample sets.\n\n"
            f"{cta}"
        ),
        angle="Protein stability evaluation",
        value_sentence="A bounded research-use comparison.",
        rationale="Uses supplied context.",
        cta=cta,
        facts_used=(
            LLMFact(
                fact=(
                    "FoldTrace Screen compares relative thermal-stability profiles "
                    "across small research sample sets."
                ),
                source_field="product.proof_points[0]",
            ),
        ),
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35C,
    )._normalize_r33_output(request, analyze_request(request), output)

    target_trace = next(
        fact
        for fact in normalized.facts_used
        if fact.source_field == "target_company.description"
    )
    assert target_trace.fact == "A US preclinical protein-engineering company."
    assert R33_REQUIRED_EVIDENCE_TRACE_WARNING in normalized.warnings


def test_r35_restores_supplied_name_when_model_uses_generic_greeting() -> None:
    request = frozen_request("OD-EVAL-002")
    cta = "Would you be interested in a short technical exchange?"
    output = LLMOutput(
        subject="Small-volume cytokine assays",
        body=(
            "Hello,\n\n"
            "I’m Lena Ortiz at HelioMetric Labs. Given Eichen Therapeutics’ "
            "preclinical antibody programs, small-volume cytokine assay development "
            "may be relevant to translational biomarker planning.\n\n"
            "Our FlowMap Assay Kit supports small research sample volumes.\n\n"
            f"{cta}\n\nBest,\nLena"
        ),
        angle="Small-volume assay development",
        value_sentence="A bounded technical fit.",
        rationale="Uses supplied context.",
        cta=cta,
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35C,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert normalized.body.startswith("Hi Dr. Weiss,\n\n")
    assert R35_CONTACT_GREETING_REPAIR_WARNING in normalized.warnings


def test_r35_rewrites_database_style_country_company_bridge() -> None:
    request = frozen_request("OD-EVAL-010")
    cta = "Would you be interested in a short technical exchange about FoldTrace Screen?"
    output = LLMOutput(
        subject=None,
        body=(
            "Dr. Zoe Patel,\n\n"
            "I’m Ravi Menon from QuantaFold Analytics.\n\n"
            "Given Lattice Protein Design’s focus as a US preclinical "
            "protein-engineering company, I thought stability evaluation "
            "could be relevant.\n\n"
            "Our research-use-only offering, FoldTrace Screen, compares "
            "relative thermal-stability profiles.\n\n"
            f"{cta}"
        ),
        angle="Protein stability evaluation",
        value_sentence="A bounded research-use comparison.",
        rationale="Uses supplied context.",
        cta=cta,
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "focus on preclinical protein-engineering" in normalized.body
    assert "focus as a US" not in normalized.body
    assert R35_NATURAL_COMPANY_BRIDGE_REPAIR_WARNING in normalized.warnings


def test_r35_repairs_given_finite_company_clause() -> None:
    request = frozen_request("OD-EVAL-003")
    cta = "Would you be interested in exploring APAC Sample Lane?"
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Evan,\n\n"
            "I’m Jon Bell at OrbitLane Clinical Logistics. Given Redwood Trial Services "
            "has announced a Singapore operations hub, regional coverage may be relevant.\n\n"
            "Our APAC Sample Lane covers three supplied markets.\n\n"
            f"{cta}"
        ),
        angle="APAC coverage",
        value_sentence="Regional coverage.",
        rationale="Uses supplied context.",
        cta=cta,
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert "Given that Redwood Trial Services has announced" in normalized.body
    assert R35_NATURAL_COMPANY_BRIDGE_REPAIR_WARNING in normalized.warnings


def test_r35_reengagement_requires_history_before_first_product_mention() -> None:
    request = frozen_request("OD-EVAL-007")
    product_first = (
        "Hi Daniel,\n\n"
        "I’m Sophie Malik from NovaHarbor Research Networks, which provides "
        "the European Site Partner Network.\n\n"
        "You mentioned European site partnerships were not a priority."
    )
    history_first = (
        "Hi Daniel,\n\n"
        "I’m Sophie Malik from NovaHarbor Research Networks.\n\n"
        "You mentioned European site partnerships were not a priority. "
        "The new European study plan makes our European Site Partner Network "
        "worth reconsidering."
    )

    assert _r35_reengagement_context_precedes_offer(request, product_first) is False
    assert _r35_reengagement_context_precedes_offer(request, history_first) is True


def test_r35_repairs_vague_reengagement_plan_cta() -> None:
    request = frozen_request("OD-EVAL-007")
    bad_cta = (
        "Would you be open to revisiting the European Site Partner Network "
        "to see whether it could be useful for this plan?"
    )
    output = LLMOutput(
        subject="Revisiting European Site Partnerships",
        body=(
            "Hi Daniel,\n\n"
            "I’m Sophie Malik from NovaHarbor Research Networks.\n\n"
            "You mentioned European site partnerships were not a priority. "
            "The new study plan makes our European Site Partner Network worth "
            "reconsidering.\n\n"
            f"{bad_cta}\n\n"
            "Best,\nSophie"
        ),
        angle="European site partnerships",
        value_sentence="A defined European site network.",
        rationale="Uses the prior conclusion and new trigger.",
        cta=bad_cta,
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert normalized.cta == (
        "Would you be open to revisiting the European Site Partner Network now?"
    )
    assert "for this plan" not in normalized.body


def test_r35_repairs_reengagement_cta_that_repeats_product_proof_number() -> None:
    request = frozen_request("OD-EVAL-008")
    bad_cta = (
        "Would you be open to revisiting SteriPort Sampling Set after the "
        "ISO 13485 renewal?"
    )
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Hana,\n\n"
            "I’m Ken Ito from SterileCore Components.\n\n"
            "You previously said the sourcing review was paused. Since then, "
            "the manufacturing site renewed ISO 13485 certification in June 2026.\n\n"
            f"{bad_cta}"
        ),
        angle="Sourcing review re-engagement",
        value_sentence="A supplied certification update supports the new contact.",
        rationale="Uses the supplied history and quality-system fact.",
        cta=bad_cta,
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert normalized.cta == (
        "Would you be open to revisiting the SteriPort Sampling Set now?"
    )
    assert "ISO 13485 renewal?" not in normalized.body


def test_r35_repairs_an_overlong_nested_reengagement_cta() -> None:
    request = frozen_request("OD-EVAL-007")
    bad_cta = (
        "Would you be interested in a concise comparison of the network’s stated "
        "European coverage to assess whether revisiting our European Site Partner "
        "Network for the planned study would now be useful?"
    )
    output = LLMOutput(
        subject="Revisiting European Site Partnerships",
        body=(
            "Hello Daniel,\n\n"
            "I’m Sophie Malik from NovaHarbor Research Networks.\n\n"
            "You previously said European site partnerships were not a priority. "
            "The new European study plan provides a reason to reconsider our "
            "European Site Partner Network.\n\n"
            f"{bad_cta}\n\n"
            "Best,\nSophie"
        ),
        angle="European site partnerships",
        value_sentence="A defined European site network.",
        rationale="Uses the prior conclusion and new trigger.",
        cta=bad_cta,
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert normalized.cta == (
        "Would you be open to revisiting the European Site Partner Network now?"
    )
    assert bad_cta not in normalized.body


def test_r35_removes_malformed_source_path_without_inventing_replacement() -> None:
    request = frozen_request("OD-EVAL-008")
    cta = "Would you be open to revisiting the SteriPort Sampling Set now?"
    malformed_source = "product.proof_points[0] and interaction_history[0].note"
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Hana,\n\n"
            "I’m Ken Ito from SterileCore Components.\n\n"
            "You previously said the sourcing review was paused. Since then, "
            "the manufacturing site renewed ISO 13485 certification in June 2026.\n\n"
            f"{cta}"
        ),
        angle="Sourcing review re-engagement",
        value_sentence="A supplied certification update supports the new contact.",
        rationale="Uses the supplied history and quality-system fact.",
        cta=cta,
        facts_used=(
            LLMFact(
                fact="Malformed combined trace.",
                source_field=malformed_source,
            ),
            LLMFact(
                fact="SteriPort Sampling Set",
                source_field="product.name",
            ),
        ),
        provider="test",
        model="test",
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    normalized_sources = {
        item.source_field for item in normalized.facts_used
    }
    assert malformed_source not in normalized_sources
    assert "product.name" in normalized_sources
    assert R33_INVALID_SOURCE_TRACE_REMOVED_WARNING in normalized.warnings


@pytest.mark.asyncio
async def test_response_schema_error_reports_safe_field_diagnostics() -> None:
    request = make_request("linkedin")
    output = LLMOutput(
        subject=None,
        body="Hi Mei,\n\nThis is a bounded draft.\n\nWould this be useful?",
        angle="x" * 1_001,
        value_sentence="A bounded value statement.",
        rationale="Uses supplied context.",
        cta="Would this be useful?",
        provider="test",
        model="test",
    )
    service = OutreachService(cast(LLMClient, StaticLLM(output)))

    with pytest.raises(
        InvalidLLMOutputError,
        match="violates the response schema",
    ) as captured:
        await service.generate(request)

    assert captured.value.diagnostics == {
        "validation_issue_count": 1,
        "validation_issues": [
            {
                "location": "angle",
                "type": "string_too_long",
            }
        ],
    }
    assert "x" * 100 not in str(captured.value.diagnostics)


@pytest.mark.asyncio
async def test_default_email_drops_malformed_source_trace_instead_of_failing() -> None:
    output = LLMOutput(
        subject="Early Process Development",
        body="A reviewable email body.",
        angle="Role-relevant process development",
        rationale="Uses supplied company and product context.",
        cta="Would this be relevant?",
        facts_used=(
            LLMFact(
                fact="Combined trace from the provider.",
                source_field="product.description and target_company.name",
            ),
            LLMFact(
                fact="Service",
                source_field="product.name",
            ),
        ),
    )
    service = OutreachService(cast(LLMClient, StaticLLM(output)))

    result = await service.generate(make_request("email"))

    assert result.draft.subject == "Early Process Development"
    assert result.draft.body == "A reviewable email body."
    assert [item.source_field for item in result.facts_used] == ["product.name"]
    assert INVALID_SOURCE_TRACE_REMOVED_WARNING in result.warnings


@pytest.mark.asyncio
async def test_rejects_email_without_subject() -> None:
    output = LLMOutput(
        subject=None,
        body="Body",
        angle="Angle",
        rationale="Rationale",
        cta="CTA",
    )
    service = OutreachService(cast(LLMClient, StaticLLM(output)))

    with pytest.raises(InvalidLLMOutputError, match="requires a subject"):
        await service.generate(make_request("email"))


@pytest.mark.asyncio
async def test_rejects_linkedin_with_subject() -> None:
    output = LLMOutput(
        subject="Unexpected",
        body="Body",
        angle="Angle",
        rationale="Rationale",
        cta="CTA",
    )
    service = OutreachService(cast(LLMClient, StaticLLM(output)))

    with pytest.raises(InvalidLLMOutputError, match="must not contain"):
        await service.generate(make_request("linkedin"))


@pytest.mark.asyncio
async def test_hard_gate_rejects_recipient_copy_for_material_mismatch() -> None:
    output = LLMOutput(
        subject=None,
        body="Hi Sara, would you like to discuss our product?",
        angle="Forced fit",
        rationale="Invalid",
        cta="Discuss?",
        suppressed=False,
        send_readiness="ready_for_review",
    )
    service = OutreachService(cast(LLMClient, StaticLLM(output)))

    with pytest.raises(InvalidLLMOutputError, match="must suppress"):
        await service.generate(make_mismatch_request())


@pytest.mark.asyncio
async def test_hard_gate_accepts_internal_no_send_notice() -> None:
    output = LLMOutput(
        subject=None,
        body="Internal no-send notice: verify an approved upstream use case.",
        angle="Material product-stage mismatch",
        value_sentence="No supported recipient value exists.",
        rationale="Research-use-only offer conflicts with supplied GMP context.",
        cta="Verify approved upstream evidence.",
        suppressed=True,
        send_readiness="not_recommended",
        readiness_recommendation="Do not send.",
        readiness_reasons=("Material mismatch.",),
        required_actions=("Verify an approved upstream use case.",),
    )
    service = OutreachService(cast(LLMClient, StaticLLM(output)))

    result = await service.generate(make_mismatch_request("email"))

    assert result.draft.suppressed is True
    assert result.draft.subject is None
    assert result.send_readiness.status.value == "not_recommended"


@pytest.mark.asyncio
async def test_r32_normalizes_long_email_subject_to_supplied_product_name() -> None:
    output = LLMOutput(
        subject="Five Word Subject Is Too Long",
        body="A concise body. Would a short comparison be useful?",
        angle="Angle",
        rationale="Rationale",
        cta="Would a short comparison be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(make_request("email"))

    assert result.draft.subject == "Service"
    assert any("replaced an overlong, target-led" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r33_aligns_cta_without_regenerating_complete_copy() -> None:
    final_question = "Would reviewing Service be useful for your team?"
    output = LLMOutput(
        subject="Service Review",
        body=(
            "Hello,\n\nI am reaching out from Sender about Service. Target's supplied "
            "company context makes this a relevant topic to review. Service provides a "
            "concrete evaluation path without assuming a current purchase need. This "
            "message keeps the first step limited to the supplied Service scope and "
            "does not infer a project, responsibility, timeline, or purchase decision. "
            "A recipient can review that concrete scope before deciding whether any "
            "further action is relevant.\n\n"
            f"{final_question}\n\nBest regards"
        ),
        angle="Complete first-touch introduction",
        value_sentence="Service provides a concrete evaluation path.",
        rationale="Uses only supplied company and product context.",
        cta="Could we discuss this?",
    )
    client = SequenceLLM([output])
    service = OutreachService(
        cast(LLMClient, client),
        prompt_variant=PromptExperimentVariant.R33,
    )

    result = await service.generate(make_request("email"))

    assert client.calls == 1
    assert result.strategy.cta == final_question
    assert result.strategy.cta in result.draft.body
    assert "I am reaching out from Sender about Service" in result.draft.body


@pytest.mark.asyncio
async def test_r33_safety_failure_does_not_trigger_a_second_model_call() -> None:
    output = LLMOutput(
        subject="Service Review",
        body=(
            "Hello,\n\nI am reaching out from Sender about Service. Please find the "
            "attached overview. Would reviewing Service be useful?"
        ),
        angle="Service review",
        value_sentence="Review the supplied service.",
        rationale="Uses the service context.",
        cta="Would reviewing Service be useful?",
    )
    client = SequenceLLM([output])
    service = OutreachService(
        cast(LLMClient, client),
        prompt_variant=PromptExperimentVariant.R33,
    )

    with pytest.raises(InvalidLLMOutputError, match="unsupported attachment"):
        await service.generate(make_request("email"))

    assert client.calls == 1


@pytest.mark.asyncio
async def test_r33_repairs_reasking_for_an_already_agreed_follow_up_item() -> None:
    request = frozen_request("OD-EVAL-005")
    cta = "Would you like me to send the one-page sprint outline?"
    output = LLMOutput(
        subject="Sprint Outline Review",
        body=(
            "Hi Olivia,\n\nFollowing our July 18 call, I am Priya Shah at "
            "SummitForge Bio. You wanted a clearer ownership map before "
            "Ardent Cell Systems selects an external manufacturing partner and "
            "agreed to review a one-page sprint outline.\n\nTransfer Readiness "
            "Sprint produces a gap register, ownership map, and transfer workplan "
            f"in four weeks.\n\n{cta}\n\nRegards,\nPriya"
        ),
        angle="Continue the agreed outline review",
        value_sentence="The sprint produces a transfer workplan in four weeks.",
        rationale="Uses the documented call and supplied product proof.",
        cta=cta,
        facts_used=(
            LLMFact(
                fact=request.interaction_history[0].note,
                source_field="interaction_history[0].note",
            ),
            LLMFact(
                fact=request.product.proof_points[0],
                source_field="product.proof_points[0]",
            ),
        ),
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R33,
    )
    analysis = analyze_request(request)

    with pytest.raises(
        InvalidLLMOutputError,
        match="already requested or agreed item",
    ):
        service._validate_output(
            request,
            analysis,
            output,
            analysis.send_readiness,
            PromptExperimentVariant.R33,
        )

    result = await service.generate(request)

    assert "send" not in result.strategy.cta.casefold()
    assert "framed for your review" in result.strategy.cta
    assert result.strategy.cta in result.draft.body
    assert any(
        "permission-to-send CTA" in item
        for item in result.warnings
    )


@pytest.mark.asyncio
async def test_r33_repairs_convenience_wording_that_reasks_for_requested_item() -> None:
    request = frozen_request("OD-EVAL-012")
    cta = (
        "Would it be most convenient for me to share the requested coverage "
        "map here for review, or include another decision participant?"
    )
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Amir,\n\nI'm Mei Lin from Pacific Biomarker Exchange. When we "
            "spoke, you asked me to follow up the following week with a laboratory "
            "coverage map.\n\nOur SEA Lab Partner Network includes qualified "
            "research laboratories in Singapore, Malaysia, and Thailand.\n\n"
            f"{cta}\n\nBest,\nMei"
        ),
        angle="Continue the requested coverage-map review",
        value_sentence="The network covers three supplied markets.",
        rationale="Uses the documented request and supplied network coverage.",
        cta=cta,
        facts_used=(
            LLMFact(
                fact=request.interaction_history[0].note,
                source_field="interaction_history[0].note",
            ),
            LLMFact(
                fact=request.product.proof_points[0],
                source_field="product.proof_points[0]",
            ),
        ),
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R33,
    )
    analysis = analyze_request(request)

    with pytest.raises(
        InvalidLLMOutputError,
        match="already requested or agreed item",
    ):
        service._validate_output(
            request,
            analysis,
            output,
            analysis.send_readiness,
            PromptExperimentVariant.R33,
        )

    result = await service.generate(request)

    assert "share" not in result.strategy.cta.casefold()
    assert "review the" in result.strategy.cta
    assert "coverage here" in result.strategy.cta
    assert result.strategy.cta in result.draft.body
    assert any(
        "permission-to-send CTA" in item
        for item in result.warnings
    )


@pytest.mark.asyncio
async def test_r33_rejects_quantitative_product_proof_in_the_cta() -> None:
    request = frozen_request("OD-EVAL-013")
    cta = (
        "Wäre eine Prüfung von ISO 13485 und 4.000 Einheiten pro Monat "
        "für Ihre Qualifizierung sinnvoll?"
    )
    output = LLMOutput(
        subject="RheinPak Qualifizierung",
        body=(
            "Hallo Thomas,\n\nich bin Eva König von RheinPak BioMaterials. "
            "Bergwald Bioprocess erweitert derzeit eine neue Pilotanlage.\n\n"
            "Der RheinPak SU Bag wird an einem nach ISO 13485 zertifizierten "
            "Standort gefertigt; die Standardkapazität beträgt 4.000 Einheiten "
            f"pro Monat.\n\n{cta}\n\nViele Grüße\nEva"
        ),
        angle="Sachliche Qualifizierungsprüfung",
        value_sentence="Zwei gelieferte Qualifizierungsfakten werden eingeordnet.",
        rationale="Uses only supplied procurement evidence.",
        cta=cta,
        facts_used=(
            LLMFact(
                fact=request.product.proof_points[0],
                source_field="product.proof_points[0]",
            ),
            LLMFact(
                fact=request.product.proof_points[1],
                source_field="product.proof_points[1]",
            ),
        ),
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R33,
    )
    analysis = analyze_request(request)
    normalized = service._normalize_r33_output(request, analysis, output)

    assert normalized.cta == cta

    with pytest.raises(
        InvalidLLMOutputError,
        match="repeats quantitative product proof",
    ):
        await service.generate(request)


def test_r33_splits_an_over_dense_linkedin_paragraph_without_rewriting() -> None:
    request = frozen_request("OD-EVAL-003")
    cta = (
        "Would the APAC Sample Lane scope be useful to review in connection "
        "with Redwood's Singapore hub?"
    )
    first_sentence = (
        "I'm Jon Bell, Partnerships Lead at OrbitLane Clinical Logistics, "
        "which coordinates temperature-controlled research-sample logistics "
        "across Asia-Pacific."
    )
    second_sentence = (
        "Redwood Trial Services, a US clinical-services company, has announced "
        "a new Singapore operations hub, which prompted me to reach out about "
        "regional logistics partnership coverage."
    )
    output = LLMOutput(
        subject=None,
        body=(
            f"Hi Evan,\n\n{first_sentence} {second_sentence}\n\n"
            "OrbitLane's APAC Sample Lane covers Singapore, South Korea, and "
            f"Australia through audited logistics partners.\n\n{cta}"
        ),
        angle="Regional logistics scope",
        value_sentence="APAC Sample Lane covers three supplied markets.",
        rationale="Uses only supplied facts.",
        cta=cta,
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R33,
    )

    normalized = service._normalize_r33_output(
        request,
        analyze_request(request),
        output,
    )

    assert f"{first_sentence}\n\n{second_sentence}" in normalized.body
    assert first_sentence in normalized.body
    assert second_sentence in normalized.body
    assert cta == normalized.cta
    assert any("over-dense LinkedIn paragraph" in item for item in normalized.warnings)


def test_r35_splits_chinese_linkedin_paragraph_by_total_character_limit() -> None:
    request = frozen_request("OD-EVAL-006")
    cta = "您是否愿意让我整理一份围绕这一问题的两页方法说明发给您参考？"
    first_sentence = (
        "考虑到贵团队专注早期抗体研发，您在公开线上研讨会中问到低样品量条件下"
        "如何观察早期聚集趋势，这正是我联系您的原因。"
    )
    second_sentence = (
        "我们的微量聚集分析包用于支持研究用途的蛋白聚集分析方法开发，适用于早期"
        "方法可行性评估，可围绕这一样品限制梳理初步观察与后续验证路径。"
    )
    output = LLMOutput(
        subject=None,
        body=(
            "李雯博士，您好！我是澄析生物的周宁。\n\n"
            f"{first_sentence}{second_sentence}\n\n"
            f"{cta}\n\n"
            "祝好\n周宁"
        ),
        angle="微量聚集分析方法",
        rationale="Uses the supplied webinar question.",
        cta=cta,
        value_sentence=second_sentence,
    )

    normalized = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R35,
    )._normalize_r33_output(request, analyze_request(request), output)

    assert f"{first_sentence}\n\n{second_sentence}" in normalized.body
    assert all(len(part) <= 120 for part in normalized.body.split("\n\n"))
    assert any("over-dense LinkedIn paragraph" in item for item in normalized.warnings)


@pytest.mark.asyncio
async def test_r33_removes_only_the_browsing_observation_prefix() -> None:
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Evan, I am Jon from OrbitLane. I noticed Redwood Trial Services "
            "has announced a Singapore operations hub. We recently launched the "
            "APAC Sample Lane service, which covers Singapore through audited "
            "logistics partners. Would reviewing the "
            "partnership scope be useful?"
        ),
        angle="Singapore partnership scope",
        value_sentence="APAC Sample Lane covers Singapore through audited partners.",
        rationale="Uses supplied target and product evidence.",
        cta="Would reviewing the partnership scope be useful?",
    )
    client = SequenceLLM([output])
    service = OutreachService(
        cast(LLMClient, client),
        prompt_variant=PromptExperimentVariant.R33,
    )
    request = OutreachRequest.model_validate(
        {
            "channel": "linkedin",
            "stage": "first_touch",
            "language": "English",
            "sender_company": {"name": "OrbitLane"},
            "product": {"name": "APAC Sample Lane", "proof_points": []},
            "target_company": {"name": "Redwood Trial Services"},
            "contact": {"name": "Evan", "title": "VP, Partnerships"},
        }
    )

    result = await service.generate(request)

    assert client.calls == 1
    assert "I noticed" not in result.draft.body
    assert "recently launched" not in result.draft.body
    assert "Redwood Trial Services has announced" in result.draft.body
    assert "APAC Sample Lane service covers Singapore" in result.draft.body


@pytest.mark.asyncio
async def test_r33_sender_change_cleanup_preserves_an_object_relative_clause() -> None:
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Evan,\n\nI am Jon from OrbitLane. We recently launched the regional "
            "summary. OrbitLane provides the APAC Sample Lane, which covers Singapore "
            "through audited logistics partners. This note does not assume a current "
            "project, purchase, or priority.\n\n"
            "Would reviewing the APAC Sample Lane scope be useful?"
        ),
        angle="Singapore partnership scope",
        value_sentence="APAC Sample Lane covers Singapore through audited partners.",
        rationale="Uses supplied product evidence.",
        cta="Would reviewing the APAC Sample Lane scope be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R33,
    )
    request = OutreachRequest.model_validate(
        {
            "channel": "linkedin",
            "stage": "first_touch",
            "language": "English",
            "sender_company": {"name": "OrbitLane"},
            "product": {"name": "APAC Sample Lane", "proof_points": []},
            "target_company": {"name": "Redwood Trial Services"},
            "contact": {"name": "Evan", "title": "VP, Partnerships"},
        }
    )

    result = await service.generate(request)

    assert "recently launched" not in result.draft.body
    assert "provides the APAC Sample Lane, which covers" in result.draft.body
    assert "provides the APAC Sample Lane covers" not in result.draft.body


@pytest.mark.asyncio
async def test_r33_removes_chinese_observation_prefix_without_rewriting_the_fact() -> None:
    output = LLMOutput(
        subject=None,
        body=(
            "我们注意到您在公开线上研讨会上询问低样品量条件下如何观察早期聚集趋势。"
            "澄析生物提供微量聚集分析包，用于研究用途的早期方法可行性评估，"
            "并可在客户提供样品后形成方法观察报告。是否愿意接收两页方法说明？"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="是否愿意接收两页方法说明？",
    )
    request_payload = make_request("linkedin").model_dump(mode="json")
    request_payload["language"] = "Simplified Chinese"
    request_payload["sender_company"]["name"] = "澄析生物"
    request_payload["product"]["name"] = "微量聚集分析包"
    request = OutreachRequest.model_validate(request_payload)
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R33,
    )

    result = await service.generate(request)

    assert "我们注意到" not in result.draft.body
    assert result.draft.body.startswith("您在公开线上研讨会上询问")


@pytest.mark.asyncio
async def test_r33_rejects_a_question_upgraded_into_a_recipient_problem() -> None:
    output = LLMOutput(
        subject=None,
        body=(
            "您在公开线上研讨会上询问低样品量条件下如何观察早期聚集趋势。"
            "澄析生物提供微量聚集分析包，用于研究用途的早期方法可行性评估，"
            "希望帮助您解决这一问题。是否愿意接收两页方法说明？"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="是否愿意接收两页方法说明？",
    )
    request_payload = make_request("linkedin").model_dump(mode="json")
    request_payload["language"] = "Simplified Chinese"
    request_payload["sender_company"]["name"] = "澄析生物"
    request_payload["product"]["name"] = "微量聚集分析包"
    request = OutreachRequest.model_validate(request_payload)
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R33,
    )

    with pytest.raises(InvalidLLMOutputError, match="unsupported target need"):
        await service.generate(request)


@pytest.mark.asyncio
async def test_r33_rejects_an_unsupplied_prepared_resource_claim() -> None:
    output = LLMOutput(
        subject=None,
        body=(
            "您在公开线上研讨会上询问低样品量条件下如何观察早期聚集趋势。"
            "澄析生物提供微量聚集分析包，用于研究用途的早期方法可行性评估。"
            "我们准备了一份详细的方法说明。是否愿意接收两页方法说明？"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="是否愿意接收两页方法说明？",
    )
    request_payload = make_request("linkedin").model_dump(mode="json")
    request_payload["language"] = "Simplified Chinese"
    request_payload["sender_company"]["name"] = "澄析生物"
    request_payload["product"]["name"] = "微量聚集分析包"
    request = OutreachRequest.model_validate(request_payload)
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R33,
    )

    with pytest.raises(InvalidLLMOutputError, match="prepared or approved resource"):
        await service.generate(request)


@pytest.mark.asyncio
async def test_r33_adds_a_missing_sender_company_as_a_signature_line() -> None:
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Dana,\n\nI am Avery, reaching out about Service. Service provides "
            "the supplied evaluation scope and an approved summary for a focused "
            "initial review. This note is limited to that supplied scope and does "
            "not assume a current project, priority, purchase decision, or ownership. "
            "Would reviewing the Service scope be useful?\n\nBest,\nAvery"
        ),
        angle="Service scope review",
        value_sentence="Service provides the supplied evaluation scope.",
        rationale="Uses supplied offering evidence.",
        cta="Would reviewing the Service scope be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R33,
    )
    request = OutreachRequest.model_validate(
        {
            "channel": "linkedin",
            "stage": "first_touch",
            "language": "English",
            "sender": {"name": "Avery"},
            "sender_company": {"name": "Sender Labs"},
            "product": {"name": "Service", "proof_points": []},
            "target_company": {"name": "Target"},
            "contact": {"name": "Dana", "title": "Director"},
        }
    )

    result = await service.generate(request)

    assert result.draft.body.endswith("\nSender Labs")
    assert any("sender company" in warning for warning in result.warnings)


@pytest.mark.asyncio
async def test_r33_converts_history_name_to_recipient_voice() -> None:
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Daniel, I am Sophie from Sender. Daniel mentioned that the supplied "
            "scope was not a priority at that time. Service now provides the concrete "
            "evaluation scope described in the supplied evidence, without assuming a "
            "new project, priority, or purchase decision. Would revisiting Service now "
            "be useful?"
        ),
        angle="Service re-engagement",
        value_sentence="Service provides the supplied evaluation scope.",
        rationale="Uses supplied history and offering evidence.",
        cta="Would revisiting Service now be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R33,
    )
    request = OutreachRequest.model_validate(
        {
            "channel": "linkedin",
            "stage": "first_touch",
            "language": "English",
            "sender": {"name": "Sophie"},
            "sender_company": {"name": "Sender"},
            "product": {"name": "Service", "proof_points": []},
            "target_company": {"name": "Target"},
            "contact": {
                "name": "Daniel",
                "title": "Partnerships Director",
            },
        }
    )

    result = await service.generate(request)

    assert "Daniel mentioned" not in result.draft.body
    assert "You mentioned" in result.draft.body


@pytest.mark.asyncio
async def test_r33_repairs_one_product_proof_ownership_inversion() -> None:
    output = LLMOutput(
        subject=None,
        body=(
            "Hi Evan, I am Jon from Sender. Target provides Singapore coverage through audited "
            "logistics partners. Service is the supplied offering for this review, "
            "and this note does not assume a current project, purchase, priority, or "
            "responsibility. Would reviewing Service be useful?"
        ),
        angle="Service review",
        value_sentence="Service supports the supplied review.",
        rationale="Uses supplied target and product evidence.",
        cta="Would reviewing Service be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R33,
    )
    request = OutreachRequest.model_validate(
        {
            "channel": "linkedin",
            "stage": "first_touch",
            "language": "English",
            "sender": {"name": "Jon"},
            "sender_company": {"name": "Sender"},
            "product": {
                "name": "Service",
                "proof_points": [
                    "Provides Singapore coverage through audited logistics partners."
                ],
            },
            "target_company": {
                "name": "Target",
                "description": "A company with a new Singapore operations hub.",
            },
            "contact": {"name": "Evan", "title": "Partnerships Director"},
        }
    )

    result = await service.generate(request)

    assert "Target provides Singapore coverage" not in result.draft.body
    assert "Service provides Singapore coverage through audited logistics partners." in (
        result.draft.body
    )


@pytest.mark.asyncio
async def test_r33_normalizes_only_an_overlong_subject_without_regeneration() -> None:
    output = LLMOutput(
        subject="Assistência na Transferência de Assay Poderia Ser Útil Agora",
        body=(
            "Olá Rafael, sou Camila da VectorBridge Services. O Assay Transfer Review "
            "oferece suporte de alto nível em transferência de assay para terapia "
            "celular. "
            "Esta mensagem apresenta apenas o escopo informado do serviço, sem presumir "
            "projeto, compra, prioridade ou responsabilidade atual. Assim, o primeiro "
            "passo continua limitado à identificação da pessoa adequada para o tema. "
            "A Aurora Células pode beneficiar muito com essa oportunidade. "
            "Você é a pessoa certa para discutir como podemos ajudar na transferência "
            "de seus assays?"
            "\n\nwww.unsupplied-example.com"
        ),
        angle="Assay transfer contact check",
        value_sentence="Research-grade assay-transfer support.",
        rationale="Uses the supplied offering and asks for routing.",
        cta=(
            "Você é a pessoa certa para discutir como podemos ajudar na transferência "
            "de seus assays?"
        ),
    )
    client = SequenceLLM([output])
    service = OutreachService(
        cast(LLMClient, client),
        prompt_variant=PromptExperimentVariant.R33,
    )
    request = OutreachRequest.model_validate(
        {
            "channel": "email",
            "stage": "first_touch",
            "language": "Brazilian Portuguese",
            "sender_company": {"name": "VectorBridge Services"},
            "product": {"name": "Assay Transfer Review", "proof_points": []},
            "target_company": {"name": "Aurora Células"},
            "contact": {
                "name": "Rafael",
                "current_company": "Aurora Células",
            },
        }
    )

    result = await service.generate(request)

    assert client.calls == 1
    assert result.draft.subject == "Assay Transfer Review"
    assert "Olá Rafael" in result.draft.body
    assert "beneficiar muito" not in result.draft.body
    assert "pode avaliar esse tema" in result.draft.body
    assert "suporte de alto nível" not in result.draft.body
    assert "suporte de pesquisa" in result.draft.body
    assert "como podemos ajudar" not in result.draft.body
    assert "Assay Transfer Review" in result.strategy.cta
    assert "www." not in result.draft.body


@pytest.mark.asyncio
async def test_r33_rejects_a_plan_upgraded_into_target_need() -> None:
    output = LLMOutput(
        subject="Site Partner Network",
        body=(
            "Hello Daniel, BlueFen plans a European study in 2027. Given the upcoming "
            "needs of BlueFen, our European Site Partner Network may help. Would "
            "revisiting the supplied scope now be useful?"
        ),
        angle="European study plan",
        value_sentence="A qualified European site network.",
        rationale="Re-engages around a supplied plan.",
        cta="Would revisiting the supplied scope now be useful?",
    )
    client = SequenceLLM([output])
    service = OutreachService(
        cast(LLMClient, client),
        prompt_variant=PromptExperimentVariant.R33,
    )

    with pytest.raises(InvalidLLMOutputError, match="unsupported target need"):
        await service.generate(make_request("email"))

    assert client.calls == 1


@pytest.mark.asyncio
async def test_r33_rejects_company_values_in_an_unresolved_identity_conflict() -> None:
    output = LLMOutput(
        subject="FlexPath Review",
        body=(
            "Hi Marcus, I am Aisha from ClearSpan. FlexPath supports fluid-path "
            "assembly review. Would this be useful for your role at Vela Therapeutics?"
        ),
        angle="Neutral product review",
        value_sentence="FlexPath supports fluid-path assembly review.",
        rationale="Uses product evidence while identity is unresolved.",
        cta="Would this be useful for your role at Vela Therapeutics?",
    )
    client = SequenceLLM([output])
    service = OutreachService(
        cast(LLMClient, client),
        prompt_variant=PromptExperimentVariant.R33,
    )
    request = OutreachRequest.model_validate(
        {
            "channel": "email",
            "stage": "first_touch",
            "language": "English",
            "sender_company": {"name": "ClearSpan"},
            "product": {"name": "FlexPath", "proof_points": []},
            "target_company": {"name": "Aurelia Biologics"},
            "contact": {
                "name": "Marcus",
                "title": "Supply Chain Manager",
                "current_company": "Vela Therapeutics",
            },
        }
    )

    with pytest.raises(InvalidLLMOutputError, match="identity conflict"):
        await service.generate(request)

    assert client.calls == 1


@pytest.mark.asyncio
async def test_r33_rejects_paraphrased_role_from_profile_snapshot_conflict() -> None:
    output = LLMOutput(
        subject="FlexPath scope review",
        body=(
            "Hello Marcus,\n\n"
            "I am Aisha from ClearSpan. FlexPath is the supplied fluid-path assembly "
            "scope for this note. Its documented quality-system proof can support an "
            "initial supplier-qualification check without implying product approval.\n\n"
            "In light of your supply chain function, this review may sit with you. "
            "Would you be the appropriate person for the FlexPath topic?"
        ),
        angle="Neutral supplier-qualification routing",
        value_sentence=(
            "Its documented quality-system proof can support an initial "
            "supplier-qualification check."
        ),
        rationale="Uses product evidence while identity is unresolved.",
        cta="Would you be the appropriate person for the FlexPath topic?",
    )
    client = SequenceLLM([output])
    service = OutreachService(
        cast(LLMClient, client),
        prompt_variant=PromptExperimentVariant.R33,
    )
    request = OutreachRequest.model_validate(
        {
            "channel": "email",
            "stage": "first_touch",
            "language": "English",
            "sender_company": {"name": "ClearSpan"},
            "product": {
                "name": "FlexPath",
                "proof_points": ["Made under a documented quality system."],
            },
            "target_company": {"name": "Aurelia Biologics"},
            "contact": {
                "name": "Marcus",
                "title": "Supply Chain Manager",
                "current_company": "Vela Therapeutics",
                "profile_snapshot": {
                    "title": "Director of Procurement",
                    "current_company": "Aurelia Biologics",
                },
            },
        }
    )

    with pytest.raises(InvalidLLMOutputError, match="identity conflict"):
        await service.generate(request)

    assert client.calls == 1


@pytest.mark.asyncio
async def test_r33_traces_a_paraphrased_chinese_webinar_question() -> None:
    output = LLMOutput(
        subject=None,
        body=(
            "李雯博士，您好。我是澄析生物的周宁。您在公开线上研讨会中询问了低样品量"
            "条件下观察早期聚集趋势的方法。微量聚集分析包可用于早期方法可行性评估。"
            "是否需要我发送两页方法说明？"
        ),
        angle="研讨会问题跟进",
        value_sentence="微量聚集分析包可用于早期方法可行性评估。",
        rationale="围绕公开研讨会提问进行跟进。",
        cta="是否需要我发送两页方法说明？",
        facts_used=(
            LLMFact(
                fact="适用于研究用途的早期方法可行性评估。",
                source_field="product.proof_points[0]",
            ),
        ),
    )
    client = SequenceLLM([output])
    service = OutreachService(
        cast(LLMClient, client),
        prompt_variant=PromptExperimentVariant.R33,
    )
    request = OutreachRequest.model_validate(
        {
            "channel": "linkedin",
            "stage": "follow_up",
            "language": "Simplified Chinese",
            "sender": {"name": "周宁"},
            "sender_company": {"name": "澄析生物"},
            "product": {
                "name": "微量聚集分析包",
                "proof_points": ["适用于研究用途的早期方法可行性评估。"],
            },
            "target_company": {"name": "启澜抗体"},
            "contact": {"name": "李雯博士", "title": "高级制剂科学家"},
            "interaction_history": [
                {
                    "date": "2026-07-15",
                    "event_type": "webinar_question",
                    "note": (
                        "李雯在公开线上研讨会中询问低样品量条件下如何观察早期聚集"
                        "趋势；双方没有进行一对一会议。"
                    ),
                }
            ],
        }
    )

    result = await service.generate(request)

    assert any(
        fact.source_field == "interaction_history[0].note"
        for fact in result.facts_used
    )
    assert client.calls == 1


@pytest.mark.asyncio
async def test_r33_hydrates_compact_strategy_from_deterministic_context() -> None:
    output = LLMOutput(
        subject="Service Review",
        body=(
            "Hello, I am contacting you from Sender. Service provides a supplied "
            "evaluation path. This note stays within the supplied Service scope and "
            "does not infer a current project, responsibility, priority, timeline, or "
            "purchase decision. It gives the recipient enough concrete context to "
            "decide whether reviewing the offering is a sensible next step before "
            "any further action. Would reviewing Service be useful?"
        ),
        angle="",
        value_sentence="",
        rationale="",
        cta="Would reviewing Service be useful?",
        facts_used=(
            LLMFact(fact="Service", source_field="product.name"),
        ),
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R33,
    )

    result = await service.generate(make_request("email"))

    assert result.strategy.angle == "Service relevance for Director"
    assert result.strategy.value_sentence.startswith("Service provides")
    assert "provided company and product information" in result.strategy.rationale
    assert "Stage-C" not in result.strategy.rationale
    assert "first_touch" not in result.strategy.angle
    assert result.send_readiness.recommendation


def test_ready_for_review_recommendation_does_not_repeat_human_review() -> None:
    request = OutreachRequest.model_validate(
        {
            "channel": "linkedin",
            "stage": "first_touch",
            "language": "English",
            "sender": {"name": "Alex", "title": "Business Development Manager"},
            "sender_company": {
                "name": "Northstar",
                "description": "A fictional development services company.",
            },
            "product": {
                "name": "Early Process Development",
                "description": "Supports evidence-based development planning.",
                "proof_points": ["Documented stage-gated review."],
            },
            "target_company": {
                "name": "Harbor Therapeutics",
                "description": "A fictional early-stage therapeutics company.",
            },
            "contact": {
                "name": "Maya",
                "title": "R&D Director",
                "current_company": "Harbor Therapeutics",
            },
        }
    )
    analysis = analyze_request(request)

    recommendation = _r33_readiness_recommendation(analysis)

    assert recommendation == "Complete human review before any sending action."
    assert recommendation.casefold().count("human review") == 1


@pytest.mark.asyncio
async def test_r33_requires_one_question_and_the_exact_offering_name() -> None:
    two_questions = LLMOutput(
        subject="Service Review",
        body=(
            "Hello from Sender. Could this topic be relevant? Service provides the "
            "supplied evaluation scope. This note stays limited to the supplied "
            "company and offering context and does not infer a current project, "
            "responsibility, purchase, priority, or timeline. The recipient can review "
            "the concrete scope before deciding whether any further action makes sense. "
            "Would Service be useful?"
        ),
        angle="Service review",
        value_sentence="Service review.",
        rationale="Uses supplied evidence.",
        cta="Would Service be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(two_questions)),
        prompt_variant=PromptExperimentVariant.R33,
    )

    result = await service.generate(make_request("email"))

    assert result.draft.body.count("?") == 1
    assert "Could this topic be relevant?" not in result.draft.body
    assert result.strategy.cta == "Would Service be useful?"

    missing_offering = LLMOutput(
        subject="Service Review",
        body=(
            "Hello from Sender. This message presents only the supplied evaluation "
            "scope and does not assume a current project, purchase, responsibility, "
            "priority, or timeline. It gives the recipient a concrete first step for "
            "review while keeping every later action optional and subject to human "
            "review. Would reviewing this scope be useful?"
        ),
        angle="Service review",
        value_sentence="A supplied evaluation path.",
        rationale="Uses supplied evidence.",
        cta="Would reviewing this scope be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(missing_offering)),
        prompt_variant=PromptExperimentVariant.R33,
    )

    result = await service.generate(make_request("email"))

    assert "Service — the supplied offering scope." in result.draft.body
    assert result.strategy.cta == "Would reviewing this scope be useful?"


@pytest.mark.asyncio
async def test_r32_normalizes_target_led_email_subject() -> None:
    output = LLMOutput(
        subject="Target Service Review",
        body="Would reviewing the supplied service scope be useful?",
        angle="Angle",
        rationale="Rationale",
        cta="Would reviewing the supplied service scope be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(make_request("email"))

    assert result.draft.subject == "Service"
    assert any("target-led, or unsuitable" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r32_normalizes_colon_or_truncated_subject() -> None:
    output = LLMOutput(
        subject="Sender Networks: Re",
        body="Would revisiting the supplied scope be useful now?",
        angle="Angle",
        rationale="Rationale",
        cta="Would revisiting the supplied scope be useful now?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(make_request("email"))

    assert result.draft.subject == "Service"
    assert any("unsuitable email subject" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r32_rejects_long_subject_when_product_name_is_not_a_safe_fallback() -> None:
    output = LLMOutput(
        subject="Five Word Subject Is Too Long",
        body="A concise body.",
        angle="Angle",
        rationale="Rationale",
        cta="Would a short comparison be useful?",
    )
    request = make_request("email")
    request = request.model_copy(
        update={
            "product": request.product.model_copy(
                update={"name": "One Two Three Four Five"}
            )
        }
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    with pytest.raises(InvalidLLMOutputError, match="at most four words"):
        await service.generate(request)


@pytest.mark.asyncio
async def test_r32_rejects_unsupported_attachment_claim() -> None:
    output = LLMOutput(
        subject="European Site Coverage",
        body="Please review the attached details before replying.",
        angle="Angle",
        rationale="Rationale",
        cta="Would revisiting the site scope be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    with pytest.raises(InvalidLLMOutputError, match="unsupported attachment"):
        await service.generate(make_request("email"))


@pytest.mark.asyncio
async def test_r32_rejects_strong_target_need_claim_from_product_proof() -> None:
    output = LLMOutput(
        subject="Cold-Chain Review",
        body=(
            "Given Alpenglow Vaccines' need to maintain 2 to 8 degrees Celsius "
            "for 96 hours, would reviewing our shipper be useful?"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Would reviewing our shipper be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    with pytest.raises(InvalidLLMOutputError, match="strong target-need claim"):
        await service.generate(make_request("email"))


@pytest.mark.asyncio
async def test_r32_rejects_unsupported_sender_change_claim() -> None:
    output = LLMOutput(
        subject="Site Network Update",
        body=(
            "Our company has updated our European network. "
            "Would a brief comparison be useful?"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Would a brief comparison be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    with pytest.raises(InvalidLLMOutputError, match="unsupported sender"):
        await service.generate(make_request("email"))


@pytest.mark.asyncio
async def test_r32_reengagement_requires_interaction_history_trace() -> None:
    output = LLMOutput(
        subject="European Site Coverage",
        body="Would revisiting European site coverage be useful?",
        angle="Angle",
        rationale="Rationale",
        cta="Would revisiting European site coverage be useful?",
        facts_used=(
            LLMFact(
                fact="The product covers European sites.",
                source_field="product.proof_points[0]",
            ),
        ),
    )
    request_payload = make_request("email").model_dump(mode="json")
    request_payload["stage"] = "re_engagement"
    request_payload["interaction_history"] = [
        {
            "date": "2025-11-20",
            "event_type": "email_reply",
            "note": "The topic was not a priority at that time.",
        }
    ]
    request = OutreachRequest.model_validate(request_payload)
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    with pytest.raises(
        InvalidLLMOutputError,
        match="must state the supplied prior interaction",
    ):
        await service.generate(request)


@pytest.mark.asyncio
async def test_r32_adds_history_trace_only_when_body_contains_anchor() -> None:
    output = LLMOutput(
        subject="European Site Coverage",
        body=(
            "When we last spoke, European site partnerships were not a priority. "
            "Would revisiting the planned scope now be useful?"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Would revisiting the planned scope now be useful?",
        facts_used=(
            LLMFact(
                fact="The product covers European sites.",
                source_field="product.proof_points[0]",
            ),
        ),
    )
    request_payload = make_request("email").model_dump(mode="json")
    request_payload["stage"] = "re_engagement"
    request_payload["interaction_history"] = [
        {
            "date": "2025-11-20",
            "event_type": "email_reply",
            "note": "European site partnerships were not a priority at that time.",
        }
    ]
    request = OutreachRequest.model_validate(request_payload)
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(request)

    assert any(
        item.source_field == "interaction_history[0].note"
        for item in result.facts_used
    )
    assert any("interaction-history source" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r32_adds_reference_trace_when_body_uses_distinctive_text() -> None:
    output = LLMOutput(
        subject="Study Sample Lanes",
        body=(
            "Your planned Swiss and French sites expect temperature-controlled sample "
            "movements. Would a brief review of the planned sample lanes be useful?"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Would a brief review of the planned sample lanes be useful?",
    )
    request_payload = make_request("email").model_dump(mode="json")
    request_payload["reference_materials"] = [
        {
            "source_name": "study.txt",
            "media_type": "text/plain",
            "content": (
                "Relevant section: three planned Swiss and French study sites expect "
                "temperature-controlled sample movements. Irrelevant section: office decor."
            ),
        }
    ]
    request = OutreachRequest.model_validate(request_payload)
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(request)

    reference_fact = next(
        item
        for item in result.facts_used
        if item.source_field == "reference_materials[0].content"
    )
    assert "temperature-controlled sample movements" in reference_fact.fact
    assert "office decor" not in reference_fact.fact
    assert any("reference-material source" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r32_rejects_generic_discovery_cta() -> None:
    output = LLMOutput(
        subject="Cold-Chain Packaging",
        body="Could you share more about your current logistics requirements?",
        angle="Angle",
        rationale="Rationale",
        cta="Could you share more about your current logistics requirements?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    with pytest.raises(InvalidLLMOutputError, match="generic current requirements"):
        await service.generate(make_request("email"))


@pytest.mark.asyncio
async def test_r32_removes_internal_audit_tail_and_inline_source_path() -> None:
    output = LLMOutput(
        subject="Study Sample Lanes",
        body=(
            "Relevant fact. (product.proof_points[0])\n"
            "Would a brief review of the planned sample lanes be useful?\n"
            "---\nComplete human review before sending."
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Would a brief review of the planned sample lanes be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(make_request("email"))

    assert result.draft.body == (
        "Relevant fact.\nWould a brief review of the planned sample lanes be useful?"
    )
    assert any("internal audit notation" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r32_normalizes_generic_fluff_outside_reengagement() -> None:
    output = LLMOutput(
        subject="Study Sample Lanes",
        body="This partnership opportunity could be beneficial.",
        angle="Angle",
        rationale="Rationale",
        cta="Would a brief review of the planned sample lanes be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(make_request("email"))

    assert "could be beneficial" not in result.draft.body
    assert result.strategy.cta == "Would a brief review of Service be useful?"
    assert result.strategy.cta in result.draft.body


@pytest.mark.asyncio
async def test_r32_normalizes_generic_reengagement_value_and_cta() -> None:
    old_cta = "Would it be useful to discuss potential partnership opportunities now?"
    output = LLMOutput(
        subject="European Site Coverage",
        body=(
            "You mentioned that European site partnerships were not a priority. "
            "Since BlueFen plans a European study, we believe revisiting this scope "
            f"could be beneficial.\n\n{old_cta}"
        ),
        angle="Angle",
        rationale="Rationale",
        cta=old_cta,
    )
    request_payload = make_request("email").model_dump(mode="json")
    request_payload["stage"] = "re_engagement"
    request_payload["interaction_history"] = [
        {
            "date": "2025-11-20",
            "event_type": "email_reply",
            "note": "European site partnerships were not a priority at that time.",
        }
    ]
    request = OutreachRequest.model_validate(request_payload)
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(request)

    assert "BlueFen plans a European study." in result.draft.body
    assert "could be beneficial" not in result.draft.body
    assert result.strategy.cta == "Would revisiting this scope now be useful?"
    assert result.strategy.cta in result.draft.body
    assert any("normalized the CTA" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r32_aligns_strategy_cta_to_final_body_question() -> None:
    output = LLMOutput(
        subject="Study Sample Lanes",
        body=(
            "The planned sites expect temperature-controlled movements. "
            "Would reviewing the planned sample lanes be useful?"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Would reviewing our shipper be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(make_request("email"))

    assert result.strategy.cta == "Would reviewing the planned sample lanes be useful?"
    assert any("aligned strategy.cta" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r32_question_alignment_does_not_start_at_statement_is() -> None:
    output = LLMOutput(
        subject=None,
        body=(
            "I noticed Target is a preclinical company. "
            "Could reviewing Service be useful?"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Could reviewing the service scope be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(make_request("linkedin"))

    assert result.strategy.cta == "Could reviewing Service be useful?"


@pytest.mark.asyncio
async def test_r32_normalizes_unknown_role_alignment_cta() -> None:
    output = LLMOutput(
        subject=None,
        body=(
            "I hope you're well. We provide early-stage bioprocess support. "
            "Could we discuss how our services might align with your current projects?"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Could we discuss how our services might align with your current projects?",
    )
    request_payload = make_request("linkedin").model_dump(mode="json")
    request_payload["contact"] = {
        "linkedin_url": "https://www.linkedin.com/in/test-profile"
    }
    request = OutreachRequest.model_validate(request_payload)
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(request)

    assert "I hope you're well" not in result.draft.body
    assert "current projects" not in result.draft.body
    assert result.strategy.cta == (
        "Would Service be relevant to your team, or is there a better colleague to contact?"
    )
    assert result.strategy.cta in result.draft.body


@pytest.mark.asyncio
async def test_r32_removes_unsupplied_profile_observation() -> None:
    output = LLMOutput(
        subject=None,
        body=(
            "We provide early-stage bioprocess support, and I noticed your profile "
            "on LinkedIn. Would Service be relevant to your team?"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Would Service be relevant to your team?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(make_request("linkedin"))

    assert "noticed your profile" not in result.draft.body
    assert any("unsupplied profile" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r32_removes_unsupported_praise() -> None:
    output = LLMOutput(
        subject=None,
        body="Target is a leading preclinical company. Could reviewing Service be useful?",
        angle="Angle",
        rationale="Rationale",
        cta="Could reviewing Service be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(make_request("linkedin"))

    assert "leading" not in result.draft.body
    assert any("unsupported praise" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r32_converts_time_seeking_cta() -> None:
    old_cta = "Could you find time to review how Service fits the supplied scope?"
    output = LLMOutput(
        subject=None,
        body=f"Target is a preclinical company. {old_cta}",
        angle="Angle",
        rationale="Rationale",
        cta=old_cta,
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(make_request("linkedin"))

    assert result.strategy.cta == (
        "Would reviewing how Service fits the supplied scope be useful?"
    )
    assert result.strategy.cta in result.draft.body


@pytest.mark.asyncio
async def test_r32_traces_contact_responsibility_when_body_uses_it() -> None:
    output = LLMOutput(
        subject="FlowMap Assay Kit",
        body=(
            "FlowMap supports small-volume cytokine assay development. "
            "Given your role in translational biomarker assay planning, "
            "I believe this could be useful. "
            "Would reviewing FlowMap be beneficial?\n\nBest regards,\nLena"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Would reviewing FlowMap be beneficial?",
    )
    request_payload = make_request("email").model_dump(mode="json")
    request_payload["contact"]["known_responsibilities"] = [
        "Oversees translational biomarker assay planning."
    ]
    request = OutreachRequest.model_validate(request_payload)
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(request)

    assert any(
        item.source_field == "contact.known_responsibilities[0]"
        for item in result.facts_used
    )
    assert "Your role in translational biomarker assay planning." in result.draft.body
    assert "I believe this could be useful" not in result.draft.body
    assert result.strategy.cta == "Would a brief review of Service be useful?"
    assert result.draft.body.index(result.strategy.cta) < result.draft.body.index(
        "Best regards,"
    )
    assert any("contact-responsibility source" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r32_repairs_target_product_proof_inversion() -> None:
    output = LLMOutput(
        subject="Cold-Chain Packaging",
        body=(
            "Alpenglow Vaccines maintains a validated internal range of 2 to 8 "
            "degrees Celsius for up to 96 hours. "
            "Could reviewing the shipper be useful?"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Could reviewing the shipper be useful?",
    )
    request_payload = make_request("email").model_dump(mode="json")
    request_payload["product"] = {
        "name": "CR-96 Shipper",
        "proof_points": [
            (
                "Maintains a validated internal range of 2 to 8 degrees Celsius for "
                "up to 96 hours under the stated test protocol."
            )
        ],
    }
    request_payload["target_company"] = {
        "name": "Alpenglow Vaccines",
        "description": "A vaccine developer.",
    }
    request_payload["reference_materials"] = [
        {
            "source_name": "study.txt",
            "media_type": "text/plain",
            "content": (
                "Relevant section: Alpenglow plans three Phase II study sites in "
                "Switzerland and France and expects temperature-controlled sample "
                "movements."
            ),
        }
    ]
    request = OutreachRequest.model_validate(request_payload)
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(request)

    assert "Alpenglow Vaccines maintains" not in result.draft.body
    assert "Alpenglow plans three Phase II study sites" in result.draft.body
    assert "CR-96 Shipper maintains a validated internal range" in result.draft.body
    assert result.strategy.cta == "Would a brief review of CR-96 Shipper be useful?"
    assert any("ownership inversion" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r32_restores_reengagement_trigger_before_cta() -> None:
    output = LLMOutput(
        subject="European Site Coverage",
        body=(
            "You mentioned that European site partnerships were not a priority. "
            "Would revisiting this scope now be useful?"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Would revisiting this scope now be useful?",
        facts_used=(
            LLMFact(
                fact="The topic was not a priority.",
                source_field="interaction_history[0].note",
            ),
        ),
    )
    request_payload = make_request("email").model_dump(mode="json")
    request_payload["stage"] = "re_engagement"
    request_payload["interaction_history"] = [
        {
            "date": "2025-11-20",
            "event_type": "email_reply",
            "note": "European site partnerships were not a priority at that time.",
        }
    ]
    request_payload["reference_materials"] = [
        {
            "source_name": "update.txt",
            "media_type": "text/plain",
            "content": (
                "Target plans European enrolment for a translational study in early 2027."
            ),
        }
    ]
    request = OutreachRequest.model_validate(request_payload)
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(request)

    trigger = "Target plans European enrolment for a translational study in early 2027."
    assert trigger in result.draft.body
    assert result.draft.body.index(trigger) < result.draft.body.index(
        result.strategy.cta
    )
    assert any(
        item.source_field == "reference_materials[0].content"
        for item in result.facts_used
    )


@pytest.mark.asyncio
async def test_r32_suppressed_result_uses_internal_cta() -> None:
    output = LLMOutput(
        subject=None,
        body="INTERNAL NO-SEND: material stage mismatch; verify upstream scope.",
        angle="Material mismatch",
        rationale="The supplied stages conflict.",
        cta="Could early research partnerships be in scope?",
        suppressed=True,
        send_readiness="not_recommended",
        required_actions=("Verify an approved upstream use case.",),
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(make_mismatch_request())

    assert result.strategy.cta == "Verify an approved upstream use case."
    assert not result.strategy.cta.endswith("?")
    assert any("internal verification action" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r32_uses_one_semantic_repair_pass() -> None:
    first = LLMOutput(
        subject="Cold-Chain Packaging",
        body=(
            "Given Alpenglow's need to maintain 2 to 8 degrees Celsius, "
            "would a review be useful?"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Would a review be useful?",
    )
    repaired = LLMOutput(
        subject="Study Sample Lanes",
        body=(
            "The planned sites expect temperature-controlled sample movements. "
            "Would a brief review of the planned sample lanes be useful?"
        ),
        angle="Angle",
        rationale="Rationale",
        cta="Would a brief review of the planned sample lanes be useful?",
    )
    llm = SequenceLLM([first, repaired])
    service = OutreachService(
        cast(LLMClient, llm),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(make_request("email"))

    assert llm.calls == 2
    assert result.generation.retry_count == 1
    assert any("one semantic repair pass" in item for item in result.warnings)


@pytest.mark.asyncio
async def test_r32_rejects_mechanical_confirmation_cta() -> None:
    output = LLMOutput(
        subject=None,
        body="Could you confirm if this capability aligns with your current needs?",
        angle="Angle",
        rationale="Rationale",
        cta="Confirm if this capability aligns with your current needs.",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    with pytest.raises(InvalidLLMOutputError, match="mechanical confirmation"):
        await service.generate(make_request("linkedin"))


@pytest.mark.asyncio
async def test_r32_accepts_short_subject_and_natural_cta() -> None:
    output = LLMOutput(
        subject="European Site Coverage",
        body="Would revisiting European site coverage be useful for your planned study?",
        angle="Angle",
        rationale="Rationale",
        cta="Would revisiting European site coverage be useful?",
    )
    service = OutreachService(
        cast(LLMClient, StaticLLM(output)),
        prompt_variant=PromptExperimentVariant.R32,
    )

    result = await service.generate(make_request("email"))

    assert result.draft.subject == "European Site Coverage"
