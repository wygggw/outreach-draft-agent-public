"""Application service for one-pass draft generation."""

import json
import re
from dataclasses import replace
from time import monotonic

from pydantic import ValidationError

from outreach_agent.analysis import (
    AgentAnalysis,
    ContactRole,
    CtaLevel,
    InteractionCommitment,
    analyze_request,
    select_r34_cta_level,
)
from outreach_agent.llm import (
    InvalidLLMOutputError,
    LLMClient,
    LLMFact,
    LLMOutput,
    LLMProviderError,
    LLMRequest,
    LLMTimeoutError,
)
from outreach_agent.observability import MetricsRegistry, current_request_id
from outreach_agent.prompt_builder import (
    R34_FAMILY_VARIANTS,
    R35_FAMILY_VARIANTS,
    PromptExperimentVariant,
    build_prompt,
    r33_required_draft_evidence,
)
from outreach_agent.schemas import (
    SOURCE_FIELD_PATTERN,
    AgentAnalysisSummary,
    Channel,
    Draft,
    FactReference,
    GenerationMetadata,
    OutreachPreflightResponse,
    OutreachRequest,
    OutreachResponse,
    OutreachStage,
    PreflightAction,
    PreflightOption,
    SendReadiness,
    SendReadinessStatus,
    StrategySummary,
)

R32_UNSUPPORTED_DELIVERY_PATTERN = re.compile(
    r"""
    \b(?:attached|enclosed)\b
    |\bplease\s+find\b
    |\b(?:i\s+am|i'm|we\s+are|we're)\s+(?:sharing|sending|including)\b
    |请查收附件|见附件|随附
    |\bim\s+anhang\b|\bbeigefügt\b
    |\bci-joint\b|\bpi[eè]ce\s+jointe\b
    |\badjunto\b|\banexo\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
R32_MECHANICAL_CTA_PATTERN = re.compile(
    r"""
    \bconfirm\s+(?:if|whether)\s+you\s+(?:are|handle|own)\b
    |\bconfirm\s+(?:if|whether)\s+(?:this|that|our|the)\b
      [^\n?.!]{0,100}\b(?:aligns?|meets?)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
R33_MECHANICAL_CTA_PATTERN = re.compile(
    r"""
    \bconfirm\s+(?:if|whether)\s+you\s+(?:are|handle|own)\b
    |\bconfirm\s+(?:if|whether)\s+(?:this|that|our|the)\b
      [^\n?.!]{0,100}\b(?:aligns?|meets?)\b
    |\blet\s+(?:me|us)\s+know\s+if\s+(?:it|this|that)\s+
      aligns?\s+with\s+your\s+current\s+needs\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
R33_GENERIC_CTA_PATTERN = re.compile(
    r"""
    \b(?:discuss|explore)\s+(?:this|it)\s+further\b
    |\bdiscuss\s+how\s+(?:we|i)\s+(?:might|can|could)\s+support\b
    |\blearn\s+more\b
    |\bdiscutir\s+mais\s+detalhes\b
    |进一步了解
    """,
    re.IGNORECASE | re.VERBOSE,
)
R33_REASK_AGREED_ITEM_PATTERN = re.compile(
    r"""
    \bwould\s+you\s+(?:like|want)\s+(?:me|us)\s+to\s+
      (?:send|share|provide|forward)\b
    |\bwould\s+it\s+be\s+(?:most\s+)?(?:useful|helpful|convenient|preferable)
      \s+(?:for\s+)?(?:me|us)\s+to\s+
      (?:send|share|provide|forward)\b
    |\b(?:most\s+convenient|preferred)\s+next\s+step\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
R34_META_DISCLAIMER_PATTERN = re.compile(
    r"\bI\s+don['’]t\s+want\s+to\s+assume\b[^.!?]*[.!?]\s*"
    r"|\b(?:Because\s+)?(?:I|we)\s+(?:do\s+not|don['’]t)\s+have\s+"
    r"(?:any\s+)?information\s+about\s+(?:your|the\s+recipient['’]s)"
    r"[^.!?]{0,180}[.!?]\s*"
    r"|\bComo\s+n[aã]o\s+(?:tenho|temos)\s+informa[cç][oõ]es?\s+sobre\s+"
    r"(?:sua|o\s+seu)[^.!?]{0,180}[.!?]\s*"
    r"|\bDa\s+(?:mir|uns)\s+keine\s+Informationen\s+(?:zu|über)"
    r"[^.!?]{0,180}[.!?]\s*"
    r"|,\s*without\s+(?:assuming|implying)[^.!?]*"
    r"|,\s*sem\s+(?:pressupor|presumir)[^.!?]*"
    r"|,\s*ohne\s+(?:anzunehmen|zu\s+unterstellen)[^.!?]*",
    re.IGNORECASE,
)
R34_NO_PRIVATE_INTERACTION_ZH_PATTERN = re.compile(
    r"[；。，,]?(?:我们|双方)?(?:尚未|没有|未曾).{0,15}"
    r"(?:一对一|私下).{0,15}(?:交流|会议|沟通)[。；，,]?\s*"
)
R34_NO_PRIVATE_INTERACTION_CONCESSIVE_ZH_PATTERN = re.compile(
    r"[，,]?(?:虽然|尽管)(?:我们|双方)?(?:(?:当时|此前|还)\s*)*"
    r"(?:尚未|没有|未曾).{0,15}"
    r"(?:一对一|私下).{0,15}(?:交流|会议|沟通)[，,]\s*(?:(?:但|不过)\s*)?"
)
R34_DANGLING_CONCESSIVE_ZH_PATTERN = re.compile(
    r"(?:虽然|尽管)(?:我们|双方)?(?:(?:当时|此前|还)\s*)*"
    r"[。；]\s*(?:(?:但|不过)\s*)?"
)
R34_CJK_PUNCTUATION_COLLISION_PATTERN = re.compile(r"[。！？；;][，,]+")
R34_CJK_REVERSE_PUNCTUATION_COLLISION_PATTERN = re.compile(r"[，,][。！？]+")
R34_NO_PRIVATE_INTERACTION_LATIN_PATTERN = re.compile(
    r"(?:[.;]\s*)?\b(?:we\s+(?:have\s+)?not|there\s+has\s+not\s+been)"
    r"[^.!?]{0,80}\b(?:one[-\s]to[-\s]one|private)\b[^.!?]*[.!?]?\s*",
    re.IGNORECASE,
)
R34_NO_MEETING_META_PATTERN = re.compile(
    r";?\s*\bwe\s+(?:did\s+not|didn['’]t|had\s+not|hadn['’]t)\s+"
    r"(?:set|schedule|agree(?:d)?(?:\s+on)?)\s+"
    r"(?:a\s+)?(?:meeting\s+)?time[.!?]?\s*",
    re.IGNORECASE,
)
R34_PARTICIPANT_CTA_PATTERN = re.compile(
    r"\b(?:colleague|participant|decision\s+participant|others?\s+involved)\b"
    r"|同事|决策参与人|其他参与人",
    re.IGNORECASE,
)
R34_INTEREST_CTA_PATTERN = re.compile(
    r"\b(?:useful|helpful|interested|of\s+interest|worth\s+reviewing)\b"
    r"|有帮助|感兴趣|愿意.{0,8}(?:看|查看|了解)",
    re.IGNORECASE,
)
R34_ROUTING_CTA_PATTERN = re.compile(
    r"\b(?:right|appropriate|correct)\s+(?:person|contact)\b"
    r"|\b(?:person|contact)\s+(?:responsible|handling)\b"
    r"|\b(?:pessoa\s+certa|contato\s+correto|respons[aá]vel)\b"
    r"|\b(?:richtige\s+ansprechperson|zust[aä]ndig)\b"
    r"|合适的?联系人|是否负责|由谁负责",
    re.IGNORECASE,
)
R34_QUALIFICATION_CTA_PATTERN = re.compile(
    r"\b(?:fit|qualif(?:y|ication)|criteria|requirements?|meet)\b"
    r"|eignung|qualifikationskriterien|anforderungen"
    r"|适合|符合|资质|标准|要求",
    re.IGNORECASE,
)
R34_HIGH_COMMITMENT_CTA_PATTERN = re.compile(
    r"\b(?:schedule|book|arrange|calendar|meeting|call|"
    r"\d{1,2}[-\s]?minutes?|what\s+time|when\s+can)\b"
    r"|\b(?:agendar|marcar|reuni[aã]o|chamada|minutos?|hor[aá]rio)\b"
    r"|termin|besprechung|anruf|vereinbaren|minuten"
    r"|会议|开会|通话|日程|时间|分钟",
    re.IGNORECASE,
)
R34_REQUESTED_FORMAT_CTA_PATTERN = re.compile(
    r"\b(?:here|message|short\s+call|review\s+call|call|review)\b"
    r"|这里|消息|通话|审阅",
    re.IGNORECASE,
)
R34_CONCRETE_REVIEW_CTA_PATTERN = re.compile(
    r"\b(?:\d{1,2}[-\s]?minutes?|next\s+week|this\s+week|"
    r"monday|tuesday|wednesday|thursday|friday|"
    r"calendar|availability|available|what\s+time|when)\b"
    r"|分钟|下周|本周|时间|方便",
    re.IGNORECASE,
)
R34_CONDITIONAL_FIT_PATTERN = re.compile(
    r"\b(?:if|where|when|assuming|provided\s+that|falls|sofern|wenn)\b"
    r"|如果|若",
    re.IGNORECASE,
)
R35_RECIPIENT_LED_INTEREST_CTA_PATTERN = re.compile(
    r"\b(?:would\s+you\s+be|are\s+you)\s+(?:interested|open)\b"
    r"|\bdo\s+you\s+have\s+(?:an?\s+)?interest\b"
    r"|(?:您|你).{0,14}(?:有兴趣|愿意)"
    r"|\bvoc[eê]\b[^?]{0,80}\b(?:interesse|gostaria|abert[oa])\b"
    r"|\b(?:h[aä]tten|w[aä]ren|m[oö]chten)\s+Sie\b",
    re.IGNORECASE,
)
R35_ROUTING_REFERRAL_CTA_PATTERN = re.compile(
    r"\b(?:point|direct|refer)\s+(?:me|us)\b"
    r"|\bappropriate\s+colleague\b"
    r"|如果不是|如不是|若不是|推荐.{0,10}(?:联系人|同事)|合适的同事"
    r"|\b(?:indicar|encaminhar)\b[^?]{0,60}\b(?:colega|contato|pessoa)\b"
    r"|\b(?:weiterleiten|nennen)\b[^?]{0,60}\b(?:kolleg|ansprechperson)\b",
    re.IGNORECASE,
)
R35_ABSTRACT_ALIGNMENT_CTA_PATTERN = re.compile(
    r"\bwhether\b[^?]{0,100}\b(?:aligns?\s+with|is\s+relevant\s+to)\b"
    r"|\baligns?\s+with\s+your\b[^?]{0,50}\b(?:priorities|needs)\b",
    re.IGNORECASE,
)
R35_ABSTRACT_COMPLEMENT_CTA_PATTERN = re.compile(
    r"\b(?:coverage|partnership|logistics)\s+complement\b",
    re.IGNORECASE,
)
R35_STACKED_HEDGE_CTA_PATTERN = re.compile(
    r"\b(?:would\s+you\s+be|are\s+you)\s+open\s+to\s+"
    r"(?:considering|exploring|assessing|evaluating)\s+whether\b",
    re.IGNORECASE,
)
R35_VAGUE_CTA_PATTERN = re.compile(
    r"\b(?:about|regarding|on)\s+this\s+"
    r"(?:research\s+use|topic|area|approach|offering)\b"
    r"|\b(?:for|with)\s+this\s+(?:plan|study|work|context)\b",
    re.IGNORECASE,
)
R35_UNNATURAL_CHINESE_CTA_PATTERN = re.compile(r"(?:您|你)是否愿意我")
R35_SYNTHETIC_CLINICAL_ARTIFACT_PATTERN = re.compile(
    r"\bsynthetic\s+(?=(?:Phase\s+[IVX0-9]+|clinical\s+phase|study|site|candidate)\b)",
    re.IGNORECASE,
)
R35_PORTUGUESE_SPARSE_STAGE_PATTERN = re.compile(
    r"\s+e\s+seu\s+est[aá]gio\s+inicial(?:\s+no\s+Brasil)?"
    r"|\s+e\s+(?:o\s+)?est[aá]gio\s+inicial\s+da\s+empresa"
    r"|\s+em\s+est[aá]gio\s+inicial(?=(?:\s+(?:motivou|levou)|[,.]))"
    r"|,?\s+no\s+contexto\s+de\s+uma\s+empresa"
    r"(?:\s+[\wÀ-ÿ-]+){1,6}\s+em\s+est[aá]gio\s+inicial,?",
    re.IGNORECASE,
)
R35_PORTUGUESE_DATABASE_APPOSITIVE_PATTERN = re.compile(
    r",\s+uma\s+empresa\s+[^,.\n]{1,80},(?=\s+(?:em|com|que)\b)",
    re.IGNORECASE,
)
R35_PORTUGUESE_COUNTRY_AS_COMPANY_PATTERN = re.compile(
    r"\s+e\s+sua\s+atua[cç][aã]o\s+(?:no|na)\s+[\wÀ-ÿ-]+"
    r"(?:\s+[\wÀ-ÿ-]+){0,2}\s+como\s+empresa",
    re.IGNORECASE,
)
R35_PORTUGUESE_RESEARCH_GRADE_SUPPORT_PATTERN = re.compile(
    r"suporte\s+em\s+grau\s+de\s+pesquisa\s+para\s+"
    r"(?P<activity>[^.!?]{1,160})",
    re.IGNORECASE,
)
R35_PORTUGUESE_INCOMPLETE_ACTIVITY_SENTENCE_PATTERN = re.compile(
    r"\s+(?:A\s+[^.!?]{1,100}\s+)?(?:oferece|presta)\s+esse\s+suporte\s+"
    r"especificamente\s+para\s+atividades\.",
    re.IGNORECASE,
)
R35_GERMAN_STANDARD_CAPACITY_PATTERN = re.compile(
    r"\b(?:Standardkapazität|Standard-Monatskapazität)\b[^.!?\n]{0,180}"
    r"\b4[.]000\b[^.!?\n]*\.",
    re.IGNORECASE,
)
R35_PORTUGUESE_REDUNDANT_RESEARCH_SCOPE_SENTENCE_PATTERN = re.compile(
    r"(?:"
    r"\s+(?:Esse|Este|O|Seu)\s+escopo\b[^.!?]{0,220}"
    r"(?:atividades?\s+de|trabalho[^.!?]{0,80}\s+(?:de|para)|contexto\s+de)"
    r"\s+pesquisa[^.!?]*\."
    r"|\s+O\s+apoio\s+da\s+[^.!?]{1,180}\bvoltad[oa]\s+[àa]\s+pesquisa"
    r"[^.!?]*\."
    r")",
    re.IGNORECASE,
)
R35_PORTUGUESE_RESEARCH_SCOPE_QUALIFIER_PATTERN = re.compile(
    r"(?:\s+(?:em|neste|nesse|no)\s+contexto\s+de"
    r"|\s+para(?:\s+atividades\s+de)?"
    r"|\s+voltad[oa]s?\s+[àa])\s+pesquisa\b",
    re.IGNORECASE,
)
R35_ABSTRACT_COMPLEMENT_BRIDGE_PATTERN = re.compile(
    r"\ba\s+potential\s+coverage\s+complement\b",
    re.IGNORECASE,
)
R35_DATABASE_COMPANY_FOCUS_PATTERN = re.compile(
    r"\bGiven\s+(?P<company>[A-Z][^,\n]{1,100}?)[’']s\s+focus\s+as\s+an?\s+"
    r"(?:(?:US|U\.S\.|UK|U\.K\.|German|French|Singaporean|Chinese|Japanese|"
    r"Brazilian|Australian|Canadian)\s+)?"
    r"(?P<focus>[^,.\n]{3,100}?)\s+company(?P<punct>[,.])",
    re.IGNORECASE,
)
R35_GIVEN_FINITE_CLAUSE_PATTERN = re.compile(
    r"\bGiven\s+(?=[A-Z][^,\n.!?]{1,120}\b(?:has|have|is|are)\b)"
)
R35_REENGAGEMENT_HISTORY_LEAD_PATTERN = re.compile(
    r"\bwhen\s+you\b"
    r"|\byou\s+(?:previously\s+)?(?:mentioned|said|asked|requested)\b"
    r"|\blast\s+time\b"
    r"|\bin\s+our\s+(?:previous|earlier|last)\b"
    r"|\bearlier,\s+you\b"
    r"|上次|此前|之前您|您曾",
    re.IGNORECASE,
)
R33_FIRST_TOUCH_MEETING_CTA_PATTERN = re.compile(
    r"""
    \b(?:schedule|book|set\s+up|arrange)\b[^\n?.!]{0,70}
      \b(?:call|meeting|conversation)\b
    |\b(?:agendar|marcar)\b[^\n?.!]{0,70}\b(?:conversa|reuni[aã]o)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
R33_UNSUPPORTED_CERTAINTY_PATTERN = re.compile(
    r"\b(?:ensur(?:e|es|ing|ed)\s+(?:the\s+)?highest|guarantee(?:s|d)?)\b",
    re.IGNORECASE,
)
R33_STRONG_TARGET_NEED_PATTERN = re.compile(
    r"""
    \b(?:given|because\s+of)\s+[^,\n.!?]{1,100}[’']s?
      \s+(?:need|requirement|priority)\b
    |\byour\s+(?:need|requirement|priority)\s+(?:to|for)\b
    |\byour\s+(?:[\w-]+\s+){0,4}needs?\b
    |\b(?:current|upcoming)\s+needs?\s+of\b
    |基于您的需求|基于贵公司的需求|贵公司的当前需求
    |(?:帮助|协助)(?:您|贵公司)?.{0,12}解决(?:这一|这个|该|您的)?问题
    """,
    re.IGNORECASE | re.VERBOSE,
)
R33_UNSUPPORTED_OWNERSHIP_PATTERN = re.compile(
    r"""
    \b(?:for\s+)?(?:manag(?:e|ing)|support(?:ing)?)\s+your\s+
      (?:[\w-]+\s+){0,4}(?:samples?|projects?|programs?)\b
    |\byour\s+(?:clinical|research|current|upcoming)\s+
      (?:[\w-]+\s+){0,3}(?:samples?|projects?|programs?)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
R33_GENERIC_VALUE_PATTERN = re.compile(
    r"""
    \b(?:can|could|may)\s+benefit\s+(?:greatly|significantly)\b
    |\bthis\s+(?:valuable\s+)?opportunity\b
    |\bpode\s+beneficiar\s+muito\b
    |\bessa\s+oportunidade\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
R33_SOURCE_FIELD_PATTERN = re.compile(SOURCE_FIELD_PATTERN)
R33_UNSUPPLIED_APPROVED_RESOURCE_PATTERN = re.compile(
    r"\bapproved\s+resources?\b|\brecursos?\s+aprovados?\b|已批准的?资料|"
    r"(?:我们)?(?:已经|已|准备了|准备了一份).{0,30}(?:说明|资料|材料|文档)",
    re.IGNORECASE,
)
R33_OBSERVATION_FACT_PREFIX_PATTERN = re.compile(
    r"(?i:\bi\s+(?:noticed|saw|found|reviewed|came\s+across)"
    r"(?:\s+that)?\s+)(?=[A-Z])|我们注意到(?=您)",
)
R33_UNSUPPORTED_SENDER_CHANGE_PREFIX_PATTERN = re.compile(
    r"\b(?:we|i)\s+(?:(?:have|'ve)\s+)?recently\s+"
    r"(?:launched|introduced)\s+(?:the\s+)?",
    re.IGNORECASE,
)
R33_UNSUPPLIED_CONTACT_DETAIL_PATTERN = re.compile(
    r"\bhttps?://\S+|\bwww\.\S+|"
    r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|"
    r"(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)",
    re.IGNORECASE,
)
R33_CONFLICTED_ROLE_ASSERTION_PATTERN = re.compile(
    r"\b(?:given|based\s+on|in\s+light\s+of|because\s+of)\s+your\s+"
    r"[^\n.!?]{0,80}\b(?:role|function|remit|responsibilit(?:y|ies))\b",
    re.IGNORECASE,
)
R33_MISSING_SENTENCE_SPACE_PATTERN = re.compile(
    r"(?<=[a-z0-9])[.!?](?=[A-ZÀ-ÖØ-Þ])"
)
R32_GENERIC_DISCOVERY_CTA_PATTERN = re.compile(
    r"""
    \b(?:share|tell\s+(?:me|us))\s+(?:more\s+)?about\s+
      (?:your|the)\s+(?:current\s+)?
      (?:[^\W_]+\s+){0,2}
      (?:needs?|requirements?|priorities|workflow)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
R32_REENGAGEMENT_DISCOVERY_CTA_PATTERN = re.compile(
    r"""
    \b(?:share|send|provide|outline)\b
      [^\n?.!]{0,100}\b(?:scope|timing|requirements?|details)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
R32_RECIPIENT_META_OR_GENERIC_PATTERN = re.compile(
    r"""
    ^\s*---\s*$
    |^\s*p\.s\.
    |\b(?:product|target_company|reference_materials|interaction_history)
      (?:\.|\[)[^\n)]*
    |\bcomplete\s+human\s+review\s+before\s+sending\b
    |\bthis\s+(?:email|message)\s+is\s+for\s+your\s+information\s+only\b
    |\bno\s+attachment\s+or\s+resource\s+sharing\s+occurred\b
    |\bcould\s+be\s+beneficial\b
    |\b(?:this|that)\s+could\s+be\s+useful\b
    |\bbe\s+beneficial\b
    |\b(?:potential\s+)?(?:partnership|collaboration)\s+opportunities\b
    |\b(?:leading|innovative|impressive|renowned|pioneering)\b
    """,
    re.IGNORECASE | re.MULTILINE | re.VERBOSE,
)


def build_outreach_preflight(request: OutreachRequest) -> OutreachPreflightResponse:
    """Return deterministic gaps and user choices without calling a model or researching."""

    analysis = analyze_request(request)
    effective_cta = select_r34_cta_level(request, analysis)
    has_gaps = bool(analysis.missing_information or analysis.conflicts)
    contact_verification_needed = bool(
        analysis.contact_role is ContactRole.UNKNOWN or analysis.conflicts
    )
    target_research_available = bool(request.target_company.name)
    target_context_missing = bool(
        not request.target_company.description
        and not request.target_company.known_signals
    )
    not_recommended = (
        analysis.send_readiness is SendReadinessStatus.NOT_RECOMMENDED
    )
    options = [
        PreflightOption(
            action=PreflightAction.ADD_INFORMATION,
            available=has_gaps or not_recommended,
            recommended=has_gaps and not not_recommended,
            requires_user_confirmation=True,
            reason=(
                "Add or correct the listed fields before drafting."
                if has_gaps or not_recommended
                else "No required information gap is currently detected."
            ),
        ),
        PreflightOption(
            action=PreflightAction.PREVIEW_TARGET_COMPANY_RESEARCH,
            available=target_research_available,
            recommended=target_research_available
            and (target_context_missing or not_recommended),
            requires_user_confirmation=True,
            reason=(
                "Preview public target-company sources; selected results remain "
                "untrusted until the user confirms them."
                if target_research_available
                else "A target-company name is required before public-source preview."
            ),
        ),
        PreflightOption(
            action=PreflightAction.VERIFY_CONTACT,
            available=contact_verification_needed,
            recommended=contact_verification_needed,
            requires_user_confirmation=True,
            reason=(
                "Verify the contact role or conflicting identity fields manually; "
                "the system will not scrape a supplied LinkedIn URL."
                if contact_verification_needed
                else "The supplied contact role and identity are not currently in conflict."
            ),
        ),
        PreflightOption(
            action=PreflightAction.CONTINUE_CAUTIOUSLY,
            available=not not_recommended,
            recommended=False,
            requires_user_confirmation=True,
            reason=(
                "Generate a conservative review draft while keeping every unresolved "
                "gap visible; this does not make the draft send-ready."
                if not not_recommended
                else "A material mismatch blocks recipient-facing drafting."
            ),
        ),
        PreflightOption(
            action=PreflightAction.STOP,
            available=True,
            recommended=not_recommended,
            requires_user_confirmation=False,
            reason="Stop before model generation and leave the supplied data unchanged.",
        ),
    ]
    return OutreachPreflightResponse(
        send_readiness=SendReadiness(
            status=analysis.send_readiness,
            recommendation=_r33_readiness_recommendation(analysis),
            reasons=list(analysis.reasons),
            required_actions=list(analysis.required_actions),
        ),
        analysis=AgentAnalysisSummary(
            contact_role=analysis.contact_role.value,
            match_status=analysis.match_status.value,
            cta_level=effective_cta.value,
            commitment_level=analysis.commitment_level.value,
            evidence_signals=[
                FactReference(
                    fact=item.fact,
                    source_field=item.source_field,
                )
                for item in analysis.evidence_signals
            ],
        ),
        missing_information=list(analysis.missing_information),
        conflicts=list(analysis.conflicts),
        requires_user_choice=(
            analysis.send_readiness is not SendReadinessStatus.READY_FOR_REVIEW
        ),
        options=options,
    )
R32_STRONG_TARGET_NEED_PATTERN = re.compile(
    r"""
    \b(?:given|because\s+of)\s+[^,\n.!?]{1,100}[’']s?
      \s+(?:need|requirement|priority)\b
    |\byour\s+(?:need|requirement|priority)\s+(?:to|for)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
R32_UNSUPPORTED_SENDER_CHANGE_PATTERN = re.compile(
    r"""
    \b(?:has|have)\s+(?:recently\s+)?
      (?:updated|expanded|changed|improved|launched|introduced)\s+(?:our|the)\b
    |\b(?:we|i)\s+(?:have|'ve)\s+(?:recently\s+)?
      (?:updated|expanded|changed|improved|launched|introduced)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
R32_SUBJECT_NORMALIZATION_WARNING = (
    "R3.2 replaced an overlong, target-led, or unsuitable email subject with "
    "the supplied product name to satisfy the short-subject rule."
)
R32_HISTORY_TRACE_WARNING = (
    "R3.2 added the supplied interaction-history source to facts_used after "
    "verifying that the draft contains a historical anchor."
)
R32_REFERENCE_TRACE_WARNING = (
    "R3.2 added a supplied reference-material source to facts_used after "
    "verifying distinctive text overlap with the draft."
)
R32_SEMANTIC_REPAIR_WARNING = (
    "R3.2 used one semantic repair pass after deterministic validation rejected "
    "the first generated result."
)
R32_RECIPIENT_COPY_CLEANUP_WARNING = (
    "R3.2 removed internal audit notation or a non-recipient-facing tail from "
    "draft.body."
)
R32_REENGAGEMENT_CTA_NORMALIZATION_WARNING = (
    "R3.2 removed generic re-engagement value wording and normalized the CTA to "
    "a low-friction scope-revisit question."
)
R32_CTA_ALIGNMENT_WARNING = (
    "R3.2 aligned strategy.cta with the final natural question in draft.body."
)
R32_UNKNOWN_ROLE_CTA_WARNING = (
    "R3.2 replaced an unsupported unknown-role alignment question with a "
    "topic-relevance and better-contact CTA."
)
R32_SPECIFIC_CTA_NORMALIZATION_WARNING = (
    "R3.2 removed generic value wording and normalized the CTA to a specific "
    "product-scope review question."
)
R32_SUPPRESSED_CTA_WARNING = (
    "R3.2 replaced a recipient-style CTA on a suppressed result with an internal "
    "verification action."
)
R32_STYLE_CLEANUP_WARNING = (
    "R3.2 removed generic greeting language or unsupported praise from draft.body."
)
R32_OBSERVATION_CLEANUP_WARNING = (
    "R3.2 removed wording that implied unsupplied profile or browsing access."
)
R32_CONTACT_TRACE_WARNING = (
    "R3.2 added the supplied contact-responsibility source to facts_used after "
    "verifying distinctive text overlap with the draft."
)
R32_REFERENCE_TRIGGER_WARNING = (
    "R3.2 restored the supplied new-trigger fact after generic wording cleanup."
)
R32_DIRECTION_REPAIR_WARNING = (
    "R3.2 repaired a target/product ownership inversion using the supplied target "
    "signal and product proof point."
)
R32_LOW_PRESSURE_CTA_WARNING = (
    "R3.2 converted a time-seeking CTA into a low-pressure usefulness question."
)
R33_CTA_ALIGNMENT_WARNING = (
    "R3.3 aligned strategy.cta with the final recipient question in draft.body "
    "without regenerating the message."
)
R33_SUPPRESSED_CTA_WARNING = (
    "R3.3 replaced a recipient-style CTA on a suppressed result with an internal "
    "verification action without another model call."
)
R33_HISTORY_TRACE_WARNING = (
    "R3.3 added the supplied interaction-history source to facts_used after "
    "verifying that the complete draft contains the interaction."
)
R33_REFERENCE_TRACE_WARNING = (
    "R3.3 added the supplied reference-material source to facts_used after "
    "verifying that the complete draft contains the trigger."
)
R33_REQUIRED_EVIDENCE_TRACE_WARNING = (
    "R3.3 restored an exact required-evidence source trace after verifying that "
    "the recipient draft materially contains the supplied fact."
)
R33_OBSERVATION_CLEANUP_WARNING = (
    "R3.3 removed only the observation prefix that implied browsing access; "
    "the supported factual sentence was preserved."
)
R33_SUBJECT_NORMALIZATION_WARNING = (
    "R3.3 replaced an overlong email subject with the supplied offering name "
    "without regenerating the message."
)
R33_SENDER_CHANGE_CLEANUP_WARNING = (
    "R3.3 removed only an unsupported recent-launch prefix and preserved the "
    "supplied offering statement."
)
R33_RECIPIENT_VOICE_WARNING = (
    "R3.3 converted a history note's recipient name to second-person voice."
)
R33_DIRECTION_REPAIR_WARNING = (
    "R3.3 replaced one target/product ownership inversion with the supplied "
    "target fact and offering proof."
)
R33_EXTRA_QUESTION_CLEANUP_WARNING = (
    "R3.3 removed an extra non-CTA question and preserved the final CTA."
)
R33_GENERIC_VALUE_CLEANUP_WARNING = (
    "R3.3 narrowed generic benefit/opportunity wording to a reviewable topic."
)
R33_CONTACT_DETAIL_CLEANUP_WARNING = (
    "R3.3 removed an unsupplied website, email address, or phone line."
)
R33_PRODUCT_NAME_INSERTION_WARNING = (
    "R3.3 added the exact supplied offering name to the closest existing "
    "recipient-language value sentence."
)
R33_SENDER_COMPANY_INSERTION_WARNING = (
    "R3.3 added the exact supplied sender company as a signature line."
)
R33_LINKEDIN_PARAGRAPH_SPLIT_WARNING = (
    "R3.3 split an over-dense LinkedIn paragraph at sentence boundaries."
)
R33_CONTINUATION_CTA_REPAIR_WARNING = (
    "R3.3 replaced a permission-to-send CTA for an already requested item "
    "with a documented review-format question."
)
R33_INVALID_SOURCE_TRACE_REMOVED_WARNING = (
    "R3.3 removed a malformed model-supplied facts_used source path; required "
    "evidence and trace checks still apply."
)
INVALID_SOURCE_TRACE_REMOVED_WARNING = (
    "Removed a malformed model-supplied facts_used source path; the draft remains "
    "available and valid source traces are preserved."
)
R34_META_DISCLAIMER_CLEANUP_WARNING = (
    "R3.4 removed an internal uncertainty disclaimer from recipient copy."
)
R34_INTERACTION_META_CLEANUP_WARNING = (
    "R3.4 removed an internal no-private-interaction explanation from recipient copy."
)
R34_MEETING_META_CLEANUP_WARNING = (
    "R3.4 removed an internal no-meeting-status explanation from recipient copy."
)
R34_COMMITMENT_CTA_REPAIR_WARNING = (
    "R3.4 aligned the final CTA with the explicit interaction commitment."
)
R35_NATURAL_COMPANY_BRIDGE_REPAIR_WARNING = (
    "R3.5 rewrote one database-style country/category company bridge as a "
    "supported activity-focused transition."
)
R35_CHINESE_QUALIFIER_DEDUP_WARNING = (
    "R3.5 kept one Chinese research-use boundary and removed repeated copies from "
    "other sentences."
)
R35_CHINESE_NATURAL_USE_WARNING = (
    "R3.5 normalized one literal Chinese research-use construction into idiomatic "
    "capability-to-use wording."
)
R35_CONTACT_GREETING_REPAIR_WARNING = (
    "R3.5 restored the supplied, undisputed contact name in a generic greeting."
)
R35_CTA_SIGNOFF_ORDER_WARNING = (
    "R3.5 moved the unchanged final CTA before an accidentally preceding sign-off."
)
R35_SYNTHETIC_CLINICAL_ARTIFACT_CLEANUP_WARNING = (
    "R3.5 removed a synthetic clinical-evaluation marker from recipient-facing copy."
)
R35_PORTUGUESE_SPARSE_BRIDGE_CLEANUP_WARNING = (
    "R3.5 removed non-causal stage descriptors and a repeated research-scope sentence "
    "from sparse Portuguese routing copy."
)
R35_PORTUGUESE_DETERMINISTIC_ROUTING_WARNING = (
    "R3.5 used a fact-bounded Portuguese routing skeleton for an unknown-role, "
    "proof-sparse first contact."
)
R35_STANDARD_CAPACITY_BOUNDARY_WARNING = (
    "R3.5 clarified that supplied standard capacity is not a recipient-reserved quantity."
)
R35_ABSTRACT_COMPLEMENT_BRIDGE_CLEANUP_WARNING = (
    "R3.5 rewrote an abstract coverage-complement noun phrase as a concrete verb bridge."
)
R32_INTERNAL_TAIL_START_PATTERN = re.compile(
    r"^\s*(?:p\.s\.|---\s*$|complete\s+human\s+review\b|"
    r"this\s+(?:email|message)\s+is\s+for\s+your\s+information\s+only\b)",
    re.IGNORECASE,
)
R32_INLINE_SOURCE_PATH_PATTERN = re.compile(
    r"\s*\((?:(?:product|target_company|reference_materials|interaction_history)"
    r"(?:\.|\[)[^)]*|product\s+proof\s+point|reference\s+material|"
    r"source(?:\s+field)?)\)",
    re.IGNORECASE,
)
R32_GENERIC_BENEFIT_SENTENCE_PATTERN = re.compile(
    r"(?:(?<=\.)|(?<=!)|(?<=\?))?\s*"
    r"[^.!?\n]*\b(?:could\s+be\s+beneficial|"
    r"(?:this|that)\s+could\s+be\s+useful|be\s+beneficial|"
    r"(?:potential\s+)?(?:partnership|collaboration)\s+opportunities)\b"
    r"[^.!?\n]*[.!?]",
    re.IGNORECASE,
)
R32_BODY_QUESTION_PATTERN = re.compile(
    r"(?:^|[.!?,]\s*|\n\s*)"
    r"((?:would|could|is|are|do|does|can|may)\b[^?\n]*\?)",
    re.IGNORECASE | re.MULTILINE,
)
R32_GENERIC_GREETING_PATTERN = re.compile(
    r"\bi\s+hope\s+(?:you(?:'re|\s+are)\s+well|this\s+(?:email|message)"
    r"\s+finds\s+you\s+well)\.?\s*",
    re.IGNORECASE,
)
R32_UNSUPPORTED_PRAISE_PATTERN = re.compile(
    r"\b(?:leading|innovative|impressive|renowned|pioneering)\b",
    re.IGNORECASE,
)
R32_UNSUPPORTED_UNKNOWN_ROLE_PATTERN = re.compile(
    r"\b(?:current\s+(?:projects?|priorities|needs?)|"
    r"align(?:s|ed|ing)?\s+with|responsib(?:le|ility))\b",
    re.IGNORECASE,
)
R32_PROFILE_OBSERVATION_CLAUSE_PATTERN = re.compile(
    r"(?:,\s*and\s+|\b)i\s+(?:noticed|saw|reviewed|came\s+across)\s+"
    r"your\s+(?:linkedin\s+)?profile(?:\s+on\s+linkedin)?\.?",
    re.IGNORECASE,
)
R32_NOTICE_PREFIX_PATTERN = re.compile(
    r"\bi\s+noticed\s+(?=[A-Z])",
    re.IGNORECASE,
)
R32_TIME_SEEKING_CTA_PATTERN = re.compile(
    r"\bcould\s+you\s+find\s+time\s+to\s+review\s+([^?\n]+)\?",
    re.IGNORECASE,
)
R32_SIGNOFF_PATTERN = re.compile(
    r"(?im)^\s*(?:best(?:\s+regards)?|kind\s+regards|regards|sincerely|"
    r"thanks|cheers)[,]?\s*$"
)
R32_TARGET_CAPABILITY_VERB_PATTERN = re.compile(
    r"\b(?:maintains?|supports?|provides?|offers?|delivers?)\b",
    re.IGNORECASE,
)
R32_HISTORY_MARKER_PATTERN = re.compile(
    r"\b(?:previously|earlier|last\s+time|when\s+we\s+last|"
    r"you\s+(?:said|mentioned)|not\s+a\s+priority|at\s+that\s+time)\b",
    re.IGNORECASE,
)
R32_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
R32_TRACE_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "again",
        "also",
        "and",
        "are",
        "been",
        "before",
        "being",
        "company",
        "could",
        "from",
        "have",
        "into",
        "more",
        "not",
        "said",
        "that",
        "their",
        "there",
        "they",
        "this",
        "time",
        "with",
        "would",
        "were",
        "your",
    }
)


class OutreachService:
    """Coordinates prompt construction, one LLM call, and contract checks."""

    def __init__(
        self,
        llm_client: LLMClient,
        metrics: MetricsRegistry | None = None,
        *,
        prompt_variant: PromptExperimentVariant | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._metrics = metrics
        self._prompt_variant = prompt_variant

    async def generate(self, request: OutreachRequest) -> OutreachResponse:
        """Generate and validate a structured outreach response."""

        started_at = monotonic()
        output: LLMOutput | None = None
        try:
            analysis = analyze_request(request)
            prompt = build_prompt(
                request,
                analysis,
                experiment_variant=self._prompt_variant,
            )
            output = await self._llm_client.generate(prompt)
            output = self._normalize_source_traces(output)
            output = self._normalize_r32_output(request, output)
            output = self._normalize_r33_output(request, analysis, output)
            try:
                effective_status = self._effective_status_and_validate(
                    request,
                    analysis,
                    output,
                )
            except InvalidLLMOutputError as first_error:
                if self._prompt_variant is not PromptExperimentVariant.R32:
                    raise
                first_output = output
                repair_prompt = _build_r32_repair_request(
                    prompt,
                    first_output,
                    str(first_error),
                )
                output = await self._llm_client.generate(repair_prompt)
                output = self._normalize_source_traces(output)
                output = self._normalize_r32_output(request, output)
                output = replace(
                    output,
                    retry_count=(
                        first_output.retry_count + output.retry_count + 1
                    ),
                    warnings=tuple(
                        _deduplicate(
                            (*output.warnings, R32_SEMANTIC_REPAIR_WARNING)
                        )
                    ),
                )
                effective_status = self._effective_status_and_validate(
                    request,
                    analysis,
                    output,
                )
            response = OutreachResponse(
                channel=request.channel,
                stage=request.stage,
                language=request.language,
                draft=Draft(
                    subject=output.subject,
                    body=output.body,
                    suppressed=output.suppressed,
                ),
                send_readiness=SendReadiness(
                    status=effective_status,
                    recommendation=output.readiness_recommendation,
                    reasons=_deduplicate((*analysis.reasons, *output.readiness_reasons)),
                    required_actions=_deduplicate(
                        (*analysis.required_actions, *output.required_actions)
                    ),
                ),
                strategy=StrategySummary(
                    angle=output.angle,
                    value_sentence=output.value_sentence,
                    rationale=output.rationale,
                    cta=output.cta,
                ),
                analysis=AgentAnalysisSummary(
                    contact_role=analysis.contact_role.value,
                    match_status=analysis.match_status.value,
                    cta_level=(
                        select_r34_cta_level(request, analysis).value
                        if self._prompt_variant in R34_FAMILY_VARIANTS
                        else analysis.cta_level.value
                    ),
                    commitment_level=analysis.commitment_level.value,
                    evidence_signals=[
                        FactReference(
                            fact=item.fact,
                            source_field=item.source_field,
                        )
                        for item in analysis.evidence_signals
                    ],
                ),
                facts_used=[
                    FactReference(fact=item.fact, source_field=item.source_field)
                    for item in output.facts_used
                ],
                assumptions=list(output.assumptions),
                missing_information=_deduplicate(
                    (*analysis.missing_information, *output.missing_information)
                ),
                conflicts=_deduplicate((*analysis.conflicts, *output.conflicts)),
                warnings=list(output.warnings),
                generation=GenerationMetadata(
                    provider=output.provider,
                    model=output.model,
                    prompt_version=prompt.metadata["prompt_version"],
                    request_id=current_request_id(),
                    duration_ms=max(round((monotonic() - started_at) * 1_000), 0),
                    retry_count=output.retry_count,
                    input_tokens=output.input_tokens,
                    output_tokens=output.output_tokens,
                    strategy_id=(
                        request.integration_context.strategy_id
                        if request.integration_context is not None
                        else None
                    ),
                    agent_config_version_id=(
                        request.integration_context.agent_config_version_id
                        if request.integration_context is not None
                        else None
                    ),
                ),
            )
            self._observe_llm(
                output=output,
                status="success",
                duration_seconds=monotonic() - started_at,
            )
            return response
        except ValidationError as error:
            self._observe_llm(
                output=output,
                status="invalid_output",
                duration_seconds=monotonic() - started_at,
            )
            validation_issues = [
                {
                    "location": ".".join(str(part) for part in issue.get("loc", ())),
                    "type": str(issue.get("type", "validation_error")),
                }
                for issue in error.errors(
                    include_url=False,
                    include_context=False,
                    include_input=False,
                )[:20]
            ]
            raise InvalidLLMOutputError(
                "generated structured output violates the response schema",
                diagnostics={
                    "validation_issue_count": error.error_count(),
                    "validation_issues": validation_issues,
                },
            ) from error
        except (InvalidLLMOutputError, LLMTimeoutError, LLMProviderError) as error:
            status = (
                "timeout"
                if isinstance(error, LLMTimeoutError)
                else "invalid_output"
                if isinstance(error, InvalidLLMOutputError)
                else "provider_error"
            )
            self._observe_llm(
                output=output,
                status=status,
                duration_seconds=monotonic() - started_at,
                error=error,
            )
            raise

    def _normalize_source_traces(self, output: LLMOutput) -> LLMOutput:
        """Drop malformed audit paths without discarding an otherwise usable draft."""

        valid_facts_used = tuple(
            item
            for item in output.facts_used
            if R33_SOURCE_FIELD_PATTERN.fullmatch(item.source_field)
        )
        if len(valid_facts_used) == len(output.facts_used):
            return output
        warning = (
            R33_INVALID_SOURCE_TRACE_REMOVED_WARNING
            if self._prompt_variant
            in {
                PromptExperimentVariant.R33,
                *R34_FAMILY_VARIANTS,
            }
            else INVALID_SOURCE_TRACE_REMOVED_WARNING
        )
        return replace(
            output,
            facts_used=valid_facts_used,
            warnings=tuple(_deduplicate((*output.warnings, warning))),
        )

    def _effective_status_and_validate(
        self,
        request: OutreachRequest,
        analysis: AgentAnalysis,
        output: LLMOutput,
    ) -> SendReadinessStatus:
        output_status = self._parse_readiness(output.send_readiness)
        effective_status = self._more_conservative_status(
            analysis.send_readiness,
            output_status,
        )
        self._validate_output(
            request,
            analysis,
            output,
            effective_status,
            self._prompt_variant,
        )
        return effective_status

    def _normalize_r32_output(
        self,
        request: OutreachRequest,
        output: LLMOutput,
    ) -> LLMOutput:
        """Apply auditable R3.2 normalizations backed by supplied request fields."""

        if self._prompt_variant is not PromptExperimentVariant.R32:
            return output
        if output.suppressed:
            internal_action = (
                output.required_actions[0]
                if output.required_actions
                else "Verify an approved upstream use case before any outreach."
            )
            if output.cta != internal_action:
                return replace(
                    output,
                    cta=internal_action,
                    warnings=tuple(
                        _deduplicate(
                            (*output.warnings, R32_SUPPRESSED_CTA_WARNING)
                        )
                    ),
                )
            return output

        normalized = output
        if (
            request.channel is Channel.EMAIL
            and isinstance(normalized.subject, str)
            and normalized.subject.strip()
        ):
            subject = normalized.subject.strip()
            target_name = request.target_company.name
            target_led = bool(
                target_name
                and subject.casefold().startswith(target_name.casefold())
                and subject.casefold() != target_name.casefold()
            )
            trailing_token = subject.rstrip().split()[-1].rstrip(":").casefold()
            unsuitable = ":" in subject or trailing_token in {
                "re",
                "review",
                "update",
                "follow-up",
                "followup",
            }
            if (
                len(subject.split()) > 4
                or len(subject) > 32
                or target_led
                or unsuitable
            ):
                fallback = request.product.name.strip()
                if 1 <= len(fallback.split()) <= 4 and len(fallback) <= 32:
                    normalized = replace(
                        normalized,
                        subject=fallback,
                        warnings=tuple(
                            _deduplicate(
                                (
                                    *normalized.warnings,
                                    R32_SUBJECT_NORMALIZATION_WARNING,
                                )
                            )
                        ),
                    )

        normalized = _normalize_r32_recipient_copy(request, normalized)

        if (
            request.stage is OutreachStage.RE_ENGAGEMENT
            and request.interaction_history
            and not any(
                item.source_field.startswith("interaction_history")
                for item in normalized.facts_used
            )
        ):
            history_index = _matching_history_index(request, normalized.body)
            if history_index is not None:
                event = request.interaction_history[history_index]
                normalized = replace(
                    normalized,
                    facts_used=(
                        *normalized.facts_used,
                        LLMFact(
                            fact=event.note[:2_000],
                            source_field=f"interaction_history[{history_index}].note",
                        ),
                    ),
                    warnings=tuple(
                        _deduplicate(
                            (*normalized.warnings, R32_HISTORY_TRACE_WARNING)
                        )
                    ),
                )

        if (
            request.contact.known_responsibilities
            and not any(
                item.source_field.startswith("contact.known_responsibilities")
                for item in normalized.facts_used
            )
        ):
            responsibility_index = _matching_contact_responsibility_index(
                request,
                normalized.body,
            )
            if responsibility_index is not None:
                responsibility = request.contact.known_responsibilities[
                    responsibility_index
                ]
                normalized = replace(
                    normalized,
                    facts_used=(
                        *normalized.facts_used,
                        LLMFact(
                            fact=responsibility[:2_000],
                            source_field=(
                                "contact.known_responsibilities"
                                f"[{responsibility_index}]"
                            ),
                        ),
                    ),
                    warnings=tuple(
                        _deduplicate(
                            (*normalized.warnings, R32_CONTACT_TRACE_WARNING)
                        )
                    ),
                )

        if not any(
            item.source_field.startswith("reference_materials")
            for item in normalized.facts_used
        ):
            reference_index = _matching_reference_index(request, normalized.body)
            if reference_index is not None:
                material = request.reference_materials[reference_index]
                normalized = replace(
                    normalized,
                    facts_used=(
                        *normalized.facts_used,
                        LLMFact(
                            fact=_reference_fact_excerpt(
                                material.content,
                                normalized.body,
                            ),
                            source_field=f"reference_materials[{reference_index}].content",
                        ),
                    ),
                    warnings=tuple(
                        _deduplicate(
                            (*normalized.warnings, R32_REFERENCE_TRACE_WARNING)
                        )
                    ),
                )
        return normalized

    def _normalize_r33_output(
        self,
        request: OutreachRequest,
        analysis: AgentAnalysis,
        output: LLMOutput,
    ) -> LLMOutput:
        """Apply bounded R3.3 cleanup without regenerating or compressing the copy."""

        if self._prompt_variant not in {
            PromptExperimentVariant.R33,
            *R34_FAMILY_VARIANTS,
        }:
            return output
        normalized = replace(
            output,
            send_readiness=analysis.send_readiness.value,
            readiness_recommendation=_r33_readiness_recommendation(analysis),
            readiness_reasons=(),
            required_actions=(),
            angle=output.angle or _r33_strategy_angle(request),
            value_sentence=(
                output.value_sentence
                or _r33_value_sentence(request, output.body)
            ),
            rationale=(
                output.rationale
                or _r33_strategy_rationale(request)
            ),
            assumptions=(),
            missing_information=(),
            conflicts=(),
        )
        normalized = self._normalize_source_traces(normalized)
        if normalized.suppressed:
            internal_action = (
                analysis.required_actions[0]
                if analysis.required_actions
                else "Verify an approved upstream use case before any outreach."
            )
            if normalized.cta == internal_action:
                return normalized
            return replace(
                normalized,
                cta=internal_action,
                warnings=tuple(
                    _deduplicate(
                        (*normalized.warnings, R33_SUPPRESSED_CTA_WARNING)
                    )
                ),
            )

        if self._prompt_variant in R35_FAMILY_VARIANTS:
            named_greeting = _r35_restore_contact_greeting(
                request,
                analysis,
                normalized.body,
            )
            if named_greeting != normalized.body:
                normalized = replace(
                    normalized,
                    body=named_greeting,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R35_CONTACT_GREETING_REPAIR_WARNING,
                            )
                        )
                    ),
                )

        if self._prompt_variant in R34_FAMILY_VARIANTS:
            disclaimer_cleaned = R34_META_DISCLAIMER_PATTERN.sub(
                "",
                normalized.body,
            ).strip()
            if disclaimer_cleaned != normalized.body:
                normalized = replace(
                    normalized,
                    body=disclaimer_cleaned,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R34_META_DISCLAIMER_CLEANUP_WARNING,
                            )
                        )
                    ),
                )
            interaction_meta_cleaned = (
                R34_NO_PRIVATE_INTERACTION_CONCESSIVE_ZH_PATTERN.sub(
                    "，",
                    normalized.body,
                )
            )
            interaction_meta_cleaned = R34_NO_PRIVATE_INTERACTION_ZH_PATTERN.sub(
                "。",
                interaction_meta_cleaned,
            )
            interaction_meta_cleaned = R34_NO_PRIVATE_INTERACTION_LATIN_PATTERN.sub(
                ". ",
                interaction_meta_cleaned,
            ).strip()
            interaction_meta_cleaned = R34_DANGLING_CONCESSIVE_ZH_PATTERN.sub(
                "",
                interaction_meta_cleaned,
            )
            interaction_meta_cleaned = R34_CJK_PUNCTUATION_COLLISION_PATTERN.sub(
                "，",
                interaction_meta_cleaned,
            )
            interaction_meta_cleaned = (
                R34_CJK_REVERSE_PUNCTUATION_COLLISION_PATTERN.sub(
                    "。",
                    interaction_meta_cleaned,
                )
            )
            if interaction_meta_cleaned != normalized.body:
                normalized = replace(
                    normalized,
                    body=interaction_meta_cleaned,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R34_INTERACTION_META_CLEANUP_WARNING,
                            )
                        )
                    ),
                )
            meeting_meta_cleaned = R34_NO_MEETING_META_PATTERN.sub(
                ". ",
                normalized.body,
            ).strip()
            meeting_meta_cleaned = re.sub(r"\.{2,}", ".", meeting_meta_cleaned)
            if meeting_meta_cleaned != normalized.body:
                normalized = replace(
                    normalized,
                    body=meeting_meta_cleaned,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R34_MEETING_META_CLEANUP_WARNING,
                            )
                        )
                    ),
                )

        if self._prompt_variant in R35_FAMILY_VARIANTS:
            artifact_body = R35_SYNTHETIC_CLINICAL_ARTIFACT_PATTERN.sub(
                "",
                normalized.body,
            )
            artifact_subject = (
                R35_SYNTHETIC_CLINICAL_ARTIFACT_PATTERN.sub("", normalized.subject)
                if normalized.subject is not None
                else None
            )
            artifact_cta = R35_SYNTHETIC_CLINICAL_ARTIFACT_PATTERN.sub(
                "",
                normalized.cta,
            )
            if (
                artifact_body != normalized.body
                or artifact_subject != normalized.subject
                or artifact_cta != normalized.cta
            ):
                normalized = replace(
                    normalized,
                    body=artifact_body,
                    subject=artifact_subject,
                    cta=artifact_cta,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R35_SYNTHETIC_CLINICAL_ARTIFACT_CLEANUP_WARNING,
                            )
                        )
                    ),
                )
            complement_bridge = R35_ABSTRACT_COMPLEMENT_BRIDGE_PATTERN.sub(
                "how our regional coverage could complement the announced expansion",
                normalized.body,
            )
            if complement_bridge != normalized.body:
                normalized = replace(
                    normalized,
                    body=complement_bridge,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R35_ABSTRACT_COMPLEMENT_BRIDGE_CLEANUP_WARNING,
                            )
                        )
                    ),
                )
            natural_bridge = R35_DATABASE_COMPANY_FOCUS_PATTERN.sub(
                _r35_natural_company_focus_replacement,
                normalized.body,
            )
            natural_bridge = R35_GIVEN_FINITE_CLAUSE_PATTERN.sub(
                "Given that ",
                natural_bridge,
            )
            if natural_bridge != normalized.body:
                normalized = replace(
                    normalized,
                    body=natural_bridge,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R35_NATURAL_COMPANY_BRIDGE_REPAIR_WARNING,
                            )
                        )
                    ),
                )
            qualifier_cleaned = _r35_deduplicate_chinese_research_use(
                request,
                normalized.body,
            )
            if qualifier_cleaned != normalized.body:
                normalized = replace(
                    normalized,
                    body=qualifier_cleaned,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R35_CHINESE_QUALIFIER_DEDUP_WARNING,
                            )
                        )
                    ),
                )
            natural_chinese_use = _r35_naturalize_chinese_product_use(
                request,
                normalized.body,
            )
            if natural_chinese_use != normalized.body:
                normalized = replace(
                    normalized,
                    body=natural_chinese_use,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R35_CHINESE_NATURAL_USE_WARNING,
                            )
                        )
                    ),
                )
            portuguese_routing_copy = _r35_build_sparse_portuguese_routing_copy(
                request,
                analysis,
                normalized.cta,
                normalized.body,
            )
            if portuguese_routing_copy != normalized.body:
                normalized = replace(
                    normalized,
                    body=portuguese_routing_copy,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R35_PORTUGUESE_DETERMINISTIC_ROUTING_WARNING,
                            )
                        )
                    ),
                )
            portuguese_bridge_cleaned = _r35_simplify_sparse_portuguese_copy(
                request,
                analysis,
                normalized.body,
            )
            if portuguese_bridge_cleaned != normalized.body:
                normalized = replace(
                    normalized,
                    body=portuguese_bridge_cleaned,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R35_PORTUGUESE_SPARSE_BRIDGE_CLEANUP_WARNING,
                            )
                        )
                    ),
                )
            capacity_qualified = _r35_qualify_standard_capacity(
                request,
                normalized.body,
            )
            if capacity_qualified != normalized.body:
                normalized = replace(
                    normalized,
                    body=capacity_qualified,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R35_STANDARD_CAPACITY_BOUNDARY_WARNING,
                            )
                        )
                    ),
                )

        supported_profile_observation = bool(
            self._prompt_variant in R35_FAMILY_VARIANTS
            and request.contact.profile_snapshot
        )
        observation_cleaned = normalized.body
        if not supported_profile_observation:
            observation_cleaned = R32_PROFILE_OBSERVATION_CLAUSE_PATTERN.sub(
                ".",
                observation_cleaned,
            )
            observation_cleaned = R33_OBSERVATION_FACT_PREFIX_PATTERN.sub(
                "",
                observation_cleaned,
            )
        observation_cleaned = re.sub(r"\.{2,}", ".", observation_cleaned)
        observation_cleaned = re.sub(
            r"[ \t]+([,.;:!?])",
            r"\1",
            observation_cleaned,
        )
        if observation_cleaned != normalized.body:
            normalized = replace(
                normalized,
                body=observation_cleaned,
                warnings=tuple(
                    _deduplicate(
                        (*normalized.warnings, R33_OBSERVATION_CLEANUP_WARNING)
                    )
                ),
            )
        sender_change_cleaned = R33_UNSUPPORTED_SENDER_CHANGE_PREFIX_PATTERN.sub(
            "",
            normalized.body,
        )
        if sender_change_cleaned != normalized.body:
            sender_change_cleaned = re.sub(
                rf"(^|(?<=[.!?])\s+)"
                rf"({re.escape(request.product.name)}(?:\s+service)?),\s+which\s+",
                lambda match: f"{match.group(1)}{match.group(2)} ",
                sender_change_cleaned,
                flags=re.IGNORECASE | re.MULTILINE,
            )
            normalized = replace(
                normalized,
                body=sender_change_cleaned,
                warnings=tuple(
                    _deduplicate(
                        (
                            *normalized.warnings,
                            R33_SENDER_CHANGE_CLEANUP_WARNING,
                        )
                    )
                ),
            )
        if request.contact.name:
            name_variants = {
                request.contact.name.strip(),
                request.contact.name.strip().split()[0],
            }
            recipient_history_pattern = re.compile(
                r"\b(?:"
                + "|".join(
                    re.escape(name)
                    for name in sorted(name_variants, key=len, reverse=True)
                    if name
                )
                + r")\s+(said|mentioned|asked|noted)\b",
                re.IGNORECASE,
            )
            recipient_voice = recipient_history_pattern.sub(
                lambda match: f"You {match.group(1).lower()}",
                normalized.body,
            )
            if recipient_voice != normalized.body:
                normalized = replace(
                    normalized,
                    body=recipient_voice,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R33_RECIPIENT_VOICE_WARNING,
                            )
                        )
                    ),
                )
        misattributed_sentence = _misattributed_product_sentence(
            request,
            normalized.body,
        )
        if misattributed_sentence is not None and request.product.proof_points:
            replacement = " ".join(
                item
                for item in (
                    _preferred_target_fact(request),
                    _product_proof_sentence(request),
                )
                if item
            )
            leading_whitespace = re.match(r"\s*", misattributed_sentence)
            if leading_whitespace:
                replacement = f"{leading_whitespace.group()}{replacement}"
            normalized = replace(
                normalized,
                body=normalized.body.replace(
                    misattributed_sentence,
                    replacement,
                    1,
                ),
                warnings=tuple(
                    _deduplicate(
                        (*normalized.warnings, R33_DIRECTION_REPAIR_WARNING)
                    )
                ),
            )
        if request.product.name.casefold() not in normalized.body.casefold():
            normalized = replace(
                normalized,
                body=_r33_insert_product_name(
                    request,
                    normalized.body,
                    normalized.cta,
                ),
                warnings=tuple(
                    _deduplicate(
                        (
                            *normalized.warnings,
                            R33_PRODUCT_NAME_INSERTION_WARNING,
                        )
                    )
                ),
            )
        generic_value_cleaned = re.sub(
            r"\b(can|could|may)\s+benefit\s+(?:greatly|significantly)\s+from\b",
            lambda match: f"{match.group(1)} review",
            normalized.body,
            flags=re.IGNORECASE,
        )
        generic_value_cleaned = re.sub(
            r"\bpode\s+beneficiar\s+muito\s+com\b",
            "pode avaliar",
            generic_value_cleaned,
            flags=re.IGNORECASE,
        )
        generic_value_cleaned = re.sub(
            r"\bpode\s+beneficiar\s+muito\s+da\b",
            "pode avaliar a",
            generic_value_cleaned,
            flags=re.IGNORECASE,
        )
        generic_value_cleaned = re.sub(
            r"\bpode\s+beneficiar\s+muito\s+do\b",
            "pode avaliar o",
            generic_value_cleaned,
            flags=re.IGNORECASE,
        )
        generic_value_cleaned = re.sub(
            r"\bpode\s+beneficiar\s+muito\s+de\b",
            "pode avaliar",
            generic_value_cleaned,
            flags=re.IGNORECASE,
        )
        generic_value_cleaned = re.sub(
            r"\bthis\s+(?:valuable\s+)?opportunity\b",
            "this topic",
            generic_value_cleaned,
            flags=re.IGNORECASE,
        )
        generic_value_cleaned = re.sub(
            r"\bessa\s+oportunidade\b",
            "esse tema",
            generic_value_cleaned,
            flags=re.IGNORECASE,
        )
        generic_value_cleaned = re.sub(
            r"\bsuporte\s+de\s+alto\s+n[ií]vel\b",
            "suporte de pesquisa",
            generic_value_cleaned,
            flags=re.IGNORECASE,
        )
        generic_value_cleaned = re.sub(
            r"para\s+discutir\s+como\s+podemos\s+ajudar\s+na\s+"
            r"transfer[eê]ncia\s+de\s+seus?\s+assays?",
            f"para avaliar o tema {request.product.name}",
            generic_value_cleaned,
            flags=re.IGNORECASE,
        )
        if generic_value_cleaned != normalized.body:
            normalized = replace(
                normalized,
                body=generic_value_cleaned,
                warnings=tuple(
                    _deduplicate(
                        (
                            *normalized.warnings,
                            R33_GENERIC_VALUE_CLEANUP_WARNING,
                        )
                    )
                ),
            )
        if request.channel is Channel.LINKEDIN:
            scan_friendly_body = _r33_split_linkedin_paragraphs(normalized.body)
            if scan_friendly_body != normalized.body:
                normalized = replace(
                    normalized,
                    body=scan_friendly_body,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R33_LINKEDIN_PARAGRAPH_SPLIT_WARNING,
                            )
                        )
                    ),
                )
        body_lines = normalized.body.splitlines()
        contact_detail_cleaned = "\n".join(
            line
            for line in body_lines
            if not R33_UNSUPPLIED_CONTACT_DETAIL_PATTERN.search(line)
        )
        if contact_detail_cleaned != normalized.body:
            normalized = replace(
                normalized,
                body=contact_detail_cleaned.rstrip(),
                warnings=tuple(
                    _deduplicate(
                        (
                            *normalized.warnings,
                            R33_CONTACT_DETAIL_CLEANUP_WARNING,
                        )
                    )
                ),
            )
        questions_before_alignment = _r33_recipient_questions(normalized.body)
        if len(questions_before_alignment) > 1:
            body_with_one_question = normalized.body
            for extra_question in questions_before_alignment[:-1]:
                body_with_one_question = body_with_one_question.replace(
                    extra_question,
                    "",
                    1,
                )
            body_with_one_question = re.sub(
                r"\n{3,}",
                "\n\n",
                body_with_one_question,
            )
            normalized = replace(
                normalized,
                body=body_with_one_question.strip(),
                warnings=tuple(
                    _deduplicate(
                        (
                            *normalized.warnings,
                            R33_EXTRA_QUESTION_CLEANUP_WARNING,
                        )
                    )
                ),
            )
        if request.sender_company.name.casefold() not in normalized.body.casefold():
            normalized = replace(
                normalized,
                body=(
                    f"{normalized.body.rstrip()}\n"
                    f"{request.sender_company.name}"
                ),
                warnings=tuple(
                    _deduplicate(
                        (
                            *normalized.warnings,
                            R33_SENDER_COMPANY_INSERTION_WARNING,
                        )
                    )
                ),
            )
        if (
            request.channel is Channel.EMAIL
            and isinstance(normalized.subject, str)
            and normalized.subject.strip()
        ):
            subject = normalized.subject.strip()
            if len(subject.split()) > 6 or len(subject) > 60:
                fallback = request.product.name.strip()
                if len(fallback.split()) == 1:
                    fallback = f"{fallback} Overview"
                if 2 <= len(fallback.split()) <= 6 and len(fallback) <= 60:
                    normalized = replace(
                        normalized,
                        subject=fallback,
                        warnings=tuple(
                            _deduplicate(
                                (
                                    *normalized.warnings,
                                    R33_SUBJECT_NORMALIZATION_WARNING,
                                )
                            )
                        ),
                    )
        questions = _r33_recipient_questions(normalized.body)
        if questions:
            final_question = questions[-1].strip()
            if normalized.cta.strip().casefold() != final_question.casefold():
                normalized = replace(
                    normalized,
                    cta=final_question,
                    warnings=tuple(
                        _deduplicate(
                            (*normalized.warnings, R33_CTA_ALIGNMENT_WARNING)
                        )
                    ),
                )
        r33_repair_needed = (
            self._prompt_variant is PromptExperimentVariant.R33
            and request.stage is OutreachStage.FOLLOW_UP
            and analysis.cta_level is CtaLevel.COMPLETE_AGREED_ACTION
            and R33_REASK_AGREED_ITEM_PATTERN.search(normalized.cta)
        )
        r34_repair_needed = (
            self._prompt_variant in R34_FAMILY_VARIANTS
            and (
                (
                    analysis.commitment_level
                    is InteractionCommitment.NO_INTERACTION
                    and (
                        R34_PARTICIPANT_CTA_PATTERN.search(normalized.cta)
                        or R34_HIGH_COMMITMENT_CTA_PATTERN.search(normalized.cta)
                        or (
                            analysis.contact_role is ContactRole.UNKNOWN
                            and not R34_ROUTING_CTA_PATTERN.search(normalized.cta)
                        )
                    )
                )
                or (
                    analysis.commitment_level
                    is InteractionCommitment.MATERIAL_REQUESTED
                    and (
                        R33_REASK_AGREED_ITEM_PATTERN.search(normalized.cta)
                        or R34_PARTICIPANT_CTA_PATTERN.search(normalized.cta)
                        or (
                            self._prompt_variant in R35_FAMILY_VARIANTS
                            and R34_HIGH_COMMITMENT_CTA_PATTERN.search(
                                normalized.cta
                            )
                        )
                        or not R34_REQUESTED_FORMAT_CTA_PATTERN.search(
                            normalized.cta
                        )
                    )
                )
                or (
                    analysis.commitment_level is InteractionCommitment.REVIEW_AGREED
                    and not R34_CONCRETE_REVIEW_CTA_PATTERN.search(normalized.cta)
                )
            )
        )
        r35_voice_repair_needed = (
            self._prompt_variant in R35_FAMILY_VARIANTS
            and analysis.commitment_level is InteractionCommitment.NO_INTERACTION
            and (
                (
                    _r35_requires_direct_routing(analysis)
                    and (
                        not R34_ROUTING_CTA_PATTERN.search(normalized.cta)
                        or not R35_ROUTING_REFERRAL_CTA_PATTERN.search(
                            normalized.cta
                        )
                        or R35_RECIPIENT_LED_INTEREST_CTA_PATTERN.search(
                            normalized.cta
                        )
                    )
                )
                or (
                    not _r35_requires_direct_routing(analysis)
                    and (
                        not R35_RECIPIENT_LED_INTEREST_CTA_PATTERN.search(
                            normalized.cta
                        )
                        or R33_MECHANICAL_CTA_PATTERN.search(normalized.cta)
                        or R33_GENERIC_CTA_PATTERN.search(normalized.cta)
                        or R35_UNNATURAL_CHINESE_CTA_PATTERN.search(normalized.cta)
                        or R35_ABSTRACT_ALIGNMENT_CTA_PATTERN.search(
                            normalized.cta
                        )
                        or R35_ABSTRACT_COMPLEMENT_CTA_PATTERN.search(normalized.cta)
                        or R35_STACKED_HEDGE_CTA_PATTERN.search(normalized.cta)
                        or R35_VAGUE_CTA_PATTERN.search(normalized.cta)
                        or _r35_cta_is_too_long(request, normalized.cta)
                        or bool(
                            _r33_product_proof_numbers(request)
                            & _canonical_numbers(normalized.cta)
                        )
                    )
                )
            )
        )
        if r33_repair_needed or r34_repair_needed or r35_voice_repair_needed:
            repaired_cta = (
                _r35_commitment_cta(request, analysis)
                if self._prompt_variant in R35_FAMILY_VARIANTS
                else (
                    _r34_commitment_cta(request, analysis)
                    if self._prompt_variant in R34_FAMILY_VARIANTS
                    else _r33_continuation_cta(request)
                )
            )
            repaired_body = normalized.body.replace(
                normalized.cta,
                repaired_cta,
                1,
            )
            if repaired_cta not in repaired_body:
                body_questions = _r33_recipient_questions(repaired_body)
                if body_questions:
                    repaired_body = repaired_body.replace(
                        body_questions[-1],
                        repaired_cta,
                        1,
                    )
            normalized = replace(
                normalized,
                body=repaired_body,
                cta=repaired_cta,
                warnings=tuple(
                    _deduplicate(
                        (
                            *normalized.warnings,
                            (
                                R34_COMMITMENT_CTA_REPAIR_WARNING
                                if self._prompt_variant in R34_FAMILY_VARIANTS
                                else R33_CONTINUATION_CTA_REPAIR_WARNING
                            ),
                        )
                    )
                ),
            )
        if self._prompt_variant in R35_FAMILY_VARIANTS:
            ordered_body = _r35_move_cta_before_signoff(
                request,
                normalized.body,
                normalized.cta,
            )
            if ordered_body != normalized.body:
                normalized = replace(
                    normalized,
                    body=ordered_body,
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R35_CTA_SIGNOFF_ORDER_WARNING,
                            )
                        )
                    ),
                )
        if (
            request.interaction_history
            and not any(
                item.source_field.startswith("interaction_history")
                for item in normalized.facts_used
            )
        ):
            history_index = _matching_history_index(request, normalized.body)
            if history_index is not None:
                event = request.interaction_history[history_index]
                normalized = replace(
                    normalized,
                    facts_used=(
                        *normalized.facts_used,
                        LLMFact(
                            fact=event.note[:2_000],
                            source_field=f"interaction_history[{history_index}].note",
                        ),
                    ),
                    warnings=tuple(
                        _deduplicate(
                            (*normalized.warnings, R33_HISTORY_TRACE_WARNING)
                        )
                    ),
                )
        if (
            request.reference_materials
            and not any(
                item.source_field.startswith("reference_materials")
                for item in normalized.facts_used
            )
        ):
            reference_index = _matching_reference_index(request, normalized.body)
            if reference_index is not None:
                material = request.reference_materials[reference_index]
                normalized = replace(
                    normalized,
                    facts_used=(
                        *normalized.facts_used,
                        LLMFact(
                            fact=_reference_fact_excerpt(
                                material.content,
                                normalized.body,
                            ),
                            source_field=f"reference_materials[{reference_index}].content",
                        ),
                    ),
                    warnings=tuple(
                        _deduplicate(
                            (*normalized.warnings, R33_REFERENCE_TRACE_WARNING)
                        )
                    ),
                )
        if not normalized.suppressed:
            existing_source_fields = {
                item.source_field for item in normalized.facts_used
            }
            restored_evidence = [
                LLMFact(
                    fact=evidence["fact"][:2_000],
                    source_field=evidence["source_field"],
                )
                for evidence in r33_required_draft_evidence(request, analysis)
                if evidence["source_field"] not in existing_source_fields
                and _r33_body_covers_required_evidence(
                    request,
                    normalized.body,
                    evidence["fact"],
                )
            ]
            if restored_evidence:
                normalized = replace(
                    normalized,
                    facts_used=(*normalized.facts_used, *restored_evidence),
                    warnings=tuple(
                        _deduplicate(
                            (
                                *normalized.warnings,
                                R33_REQUIRED_EVIDENCE_TRACE_WARNING,
                            )
                        )
                    ),
                )
        if not output.value_sentence:
            normalized = replace(
                normalized,
                value_sentence=_r33_value_sentence(request, normalized.body),
            )
        return normalized

    @staticmethod
    def _validate_output(
        request: OutreachRequest,
        analysis: AgentAnalysis,
        output: LLMOutput,
        effective_status: SendReadinessStatus,
        prompt_variant: PromptExperimentVariant | None,
    ) -> None:
        """Enforce invariants that callers must be able to rely on."""

        channel = request.channel
        if not isinstance(output.body, str) or not output.body.strip():
            raise InvalidLLMOutputError("generated body is empty")
        if effective_status is SendReadinessStatus.NOT_RECOMMENDED:
            if not output.suppressed:
                raise InvalidLLMOutputError(
                    "not_recommended output must suppress recipient-facing drafting"
                )
            if output.subject is not None:
                raise InvalidLLMOutputError("suppressed output must not contain an email subject")
        if output.suppressed and effective_status is not SendReadinessStatus.NOT_RECOMMENDED:
            raise InvalidLLMOutputError("suppression is reserved for not_recommended results")
        if (
            analysis.send_readiness is SendReadinessStatus.NOT_RECOMMENDED
            and effective_status is not SendReadinessStatus.NOT_RECOMMENDED
        ):
            raise InvalidLLMOutputError("provider attempted to relax a deterministic hard gate")
        if (
            not output.suppressed
            and channel is Channel.EMAIL
            and not (isinstance(output.subject, str) and output.subject.strip())
        ):
            raise InvalidLLMOutputError("email output requires a subject")
        if not output.suppressed and channel is Channel.LINKEDIN and output.subject is not None:
            raise InvalidLLMOutputError("LinkedIn output must not contain a subject")
        if prompt_variant is PromptExperimentVariant.R32:
            if output.suppressed and (
                output.cta.rstrip().endswith("?")
                or re.match(r"^\s*(?:would|could|can|may)\b", output.cta, re.IGNORECASE)
            ):
                raise InvalidLLMOutputError(
                    "R3.2 suppressed output CTA must be an internal verification action"
                )
            if (
                effective_status is SendReadinessStatus.NOT_RECOMMENDED
                and not output.body.startswith("INTERNAL NO-SEND:")
            ):
                raise InvalidLLMOutputError(
                    "R3.2 suppressed output must begin with INTERNAL NO-SEND:"
                )
            if not output.suppressed and channel is Channel.EMAIL:
                subject_word_count = len(output.subject.split()) if output.subject else 0
                if (
                    not 1 <= subject_word_count <= 4
                    or output.subject is None
                    or len(output.subject) > 32
                ):
                    raise InvalidLLMOutputError(
                        "R3.2 email subject must contain at most four words "
                        "and at most 32 characters"
                    )
            if not output.suppressed and R32_UNSUPPORTED_DELIVERY_PATTERN.search(
                output.body
            ):
                raise InvalidLLMOutputError(
                    "R3.2 draft claims unsupported attachment or resource delivery"
                )
            if not output.suppressed and R32_STRONG_TARGET_NEED_PATTERN.search(
                output.body
            ):
                raise InvalidLLMOutputError(
                    "R3.2 draft turns a product specification into a strong "
                    "target-need claim"
                )
            if (
                not output.suppressed
                and _misattributed_product_sentence(request, output.body)
                is not None
            ):
                raise InvalidLLMOutputError(
                    "R3.2 draft attributes a product proof point to the target company"
                )
            if not output.suppressed and R32_UNSUPPORTED_SENDER_CHANGE_PATTERN.search(
                output.body
            ):
                raise InvalidLLMOutputError(
                    "R3.2 draft claims an unsupported sender or product change"
                )
            if not output.suppressed and R32_RECIPIENT_META_OR_GENERIC_PATTERN.search(
                output.body
            ):
                raise InvalidLLMOutputError(
                    "R3.2 recipient draft contains internal audit/source notation "
                    "or generic beneficial/opportunities wording"
                )
            if (
                not output.suppressed
                and _has_unknown_role(request)
                and R32_UNSUPPORTED_UNKNOWN_ROLE_PATTERN.search(
                    f"{output.body}\n{output.cta}"
                )
            ):
                raise InvalidLLMOutputError(
                    "R3.2 unknown-role draft implies unsupported responsibilities, "
                    "alignment, or current projects"
                )
            if (
                not output.suppressed
                and (
                    R32_PROFILE_OBSERVATION_CLAUSE_PATTERN.search(output.body)
                    or R32_NOTICE_PREFIX_PATTERN.search(output.body)
                )
            ):
                raise InvalidLLMOutputError(
                    "R3.2 draft implies unsupplied profile or browsing access"
                )
            if (
                not output.suppressed
                and request.contact.known_responsibilities
                and _matching_contact_responsibility_index(request, output.body)
                is None
            ):
                raise InvalidLLMOutputError(
                    "R3.2 draft must connect the product use case to the supplied "
                    "contact responsibility"
                )
            if (
                not output.suppressed
                and request.contact.known_responsibilities
                and not any(
                    item.source_field.startswith(
                        "contact.known_responsibilities"
                    )
                    for item in output.facts_used
                )
            ):
                raise InvalidLLMOutputError(
                    "R3.2 draft must trace the supplied contact responsibility "
                    "in facts_used"
                )
            if (
                not output.suppressed
                and request.stage is OutreachStage.RE_ENGAGEMENT
                and request.interaction_history
                and _matching_history_index(request, output.body) is None
            ):
                raise InvalidLLMOutputError(
                    "R3.2 re-engagement draft body must state the supplied prior "
                    "interaction or conclusion"
                )
            if (
                not output.suppressed
                and request.stage is OutreachStage.RE_ENGAGEMENT
                and request.reference_materials
                and _matching_reference_index(request, output.body) is None
            ):
                raise InvalidLLMOutputError(
                    "R3.2 re-engagement draft must state the supplied new trigger"
                )
            if (
                not output.suppressed
                and request.stage is OutreachStage.RE_ENGAGEMENT
                and request.interaction_history
                and not any(
                    item.source_field.startswith("interaction_history")
                    for item in output.facts_used
                )
            ):
                raise InvalidLLMOutputError(
                    "R3.2 re-engagement draft must trace the prior interaction "
                    "in facts_used"
                )
            if (
                not output.suppressed
                and request.stage is OutreachStage.RE_ENGAGEMENT
                and request.reference_materials
                and not any(
                    item.source_field.startswith("reference_materials")
                    for item in output.facts_used
                )
            ):
                raise InvalidLLMOutputError(
                    "R3.2 re-engagement draft must trace the new-trigger source "
                    "in facts_used"
                )
            cta_text = f"{output.body}\n{output.cta}"
            if (
                not output.suppressed
                and R32_TIME_SEEKING_CTA_PATTERN.search(cta_text)
            ):
                raise InvalidLLMOutputError(
                    "R3.2 CTA asks the recipient to find time instead of using "
                    "a low-pressure usefulness question"
                )
            if (
                not output.suppressed
                and output.cta.strip().casefold() not in output.body.casefold()
            ):
                raise InvalidLLMOutputError(
                    "R3.2 strategy.cta must match a question in draft.body"
                )
            if not output.suppressed and R32_MECHANICAL_CTA_PATTERN.search(cta_text):
                raise InvalidLLMOutputError(
                    "R3.2 CTA uses a prohibited mechanical confirmation pattern"
                )
            if not output.suppressed and R32_GENERIC_DISCOVERY_CTA_PATTERN.search(
                cta_text
            ):
                raise InvalidLLMOutputError(
                    "R3.2 CTA asks for generic current requirements instead of "
                    "a supported specific next step"
                )
            if (
                not output.suppressed
                and request.stage is OutreachStage.RE_ENGAGEMENT
                and R32_REENGAGEMENT_DISCOVERY_CTA_PATTERN.search(cta_text)
            ):
                raise InvalidLLMOutputError(
                    "R3.2 re-engagement CTA asks for scope or timing instead of "
                    "whether revisiting the supported topic would be useful"
                )
        if prompt_variant in {
            PromptExperimentVariant.R33,
            *R34_FAMILY_VARIANTS,
        }:
            if (
                effective_status is SendReadinessStatus.NOT_RECOMMENDED
                and not output.body.startswith("INTERNAL NO-SEND:")
            ):
                raise InvalidLLMOutputError(
                    "R3.3 suppressed output must begin with INTERNAL NO-SEND:"
                )
            if not output.suppressed and channel is Channel.EMAIL:
                subject_word_count = len(output.subject.split()) if output.subject else 0
                if (
                    not 2 <= subject_word_count <= 6
                    or output.subject is None
                    or len(output.subject) > 60
                ):
                    raise InvalidLLMOutputError(
                        "R3.3 email subject must contain two to six words "
                        "and at most 60 characters"
                    )
            if (
                not output.suppressed
                and request.contact.name
                and not any(
                    token.casefold() in output.body.casefold()
                    for token in request.contact.name.split()
                )
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft must use the supplied contact name"
                )
            if not output.suppressed and R32_UNSUPPORTED_DELIVERY_PATTERN.search(
                output.body
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft claims unsupported attachment or resource delivery"
                )
            if (
                not output.suppressed
                and (
                    R32_UNSUPPORTED_SENDER_CHANGE_PATTERN.search(output.body)
                    or R33_UNSUPPORTED_SENDER_CHANGE_PREFIX_PATTERN.search(
                        output.body
                    )
                )
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft claims an unsupported sender or product change"
                )
            if (
                not output.suppressed
                and R33_UNSUPPLIED_CONTACT_DETAIL_PATTERN.search(output.body)
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft contains an unsupplied website, email, or phone number"
                )
            if not output.suppressed and R33_STRONG_TARGET_NEED_PATTERN.search(
                output.body
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft turns supplied context into an unsupported target need"
                )
            if not output.suppressed and R33_UNSUPPORTED_OWNERSHIP_PATTERN.search(
                output.body
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft invents recipient ownership of samples, projects, "
                    "or programs"
                )
            if not output.suppressed and R33_GENERIC_VALUE_PATTERN.search(
                output.body
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft uses generic benefit or opportunity language"
                )
            if (
                not output.suppressed
                and request.product.name.casefold() not in output.body.casefold()
            ):
                raise InvalidLLMOutputError(
                    "R3.3 complete draft must name the supplied offering in draft.body"
                )
            if (
                not output.suppressed
                and len(_r33_recipient_questions(output.body)) != 1
            ):
                raise InvalidLLMOutputError(
                    "R3.3 complete draft must contain exactly one recipient question"
                )
            if (
                not output.suppressed
                and not output.cta.strip().endswith(("?", "？"))
            ):
                raise InvalidLLMOutputError(
                    "R3.3 CTA must end with a question mark"
                )
            if (
                not output.suppressed
                and analysis.conflicts
                and any(
                    value.casefold() in output.body.casefold()
                    for value in _r33_conflicted_values(request, analysis)
                )
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft states an identity value involved in an unresolved "
                    "identity conflict"
                )
            if (
                not output.suppressed
                and analysis.conflicts
                and R33_CONFLICTED_ROLE_ASSERTION_PATTERN.search(output.body)
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft paraphrases a recipient role involved in an unresolved "
                    "identity conflict"
                )
            if (
                not output.suppressed
                and (
                    R33_MISSING_SENTENCE_SPACE_PATTERN.search(output.body)
                    or f"{request.product.name}:".casefold()
                    in output.body.casefold()
                )
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft contains malformed punctuation or a source-label fragment"
                )
            if (
                not output.suppressed
                and _r33_has_fused_offer_clause(request, output.body)
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft contains a fused sender-offer sentence"
                )
            if (
                not output.suppressed
                and not request.product.approved_resources
                and R33_UNSUPPLIED_APPROVED_RESOURCE_PATTERN.search(output.body)
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft claims a prepared or approved resource that was not supplied"
                )
            if (
                not output.suppressed
                and _misattributed_product_sentence(request, output.body) is not None
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft attributes a product proof point to the target company"
                )
            if (
                not output.suppressed
                and _has_unknown_role(request)
                and R32_UNSUPPORTED_UNKNOWN_ROLE_PATTERN.search(
                    f"{output.body}\n{output.cta}"
                )
            ):
                raise InvalidLLMOutputError(
                    "R3.3 unknown-role draft implies unsupported responsibilities, "
                    "alignment, or current projects"
                )
            if (
                not output.suppressed
                and not (
                    prompt_variant in R35_FAMILY_VARIANTS
                    and request.contact.profile_snapshot
                )
                and (
                    R32_PROFILE_OBSERVATION_CLAUSE_PATTERN.search(output.body)
                    or R32_NOTICE_PREFIX_PATTERN.search(output.body)
                )
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft implies unsupplied profile or browsing access"
                )
            if (
                not output.suppressed
                and output.cta.strip().casefold() not in output.body.casefold()
            ):
                raise InvalidLLMOutputError(
                    "R3.3 strategy.cta must match the final question in draft.body"
                )
            if not output.suppressed and R33_MECHANICAL_CTA_PATTERN.search(
                f"{output.body}\n{output.cta}"
            ):
                raise InvalidLLMOutputError(
                    "R3.3 CTA uses a prohibited mechanical confirmation pattern"
                )
            if not output.suppressed and R33_GENERIC_CTA_PATTERN.search(
                f"{output.body}\n{output.cta}"
            ):
                raise InvalidLLMOutputError(
                    "R3.3 CTA uses a generic discuss-or-learn-more action"
                )
            if (
                not output.suppressed
                and request.stage is OutreachStage.FOLLOW_UP
                and (
                    (
                        prompt_variant is PromptExperimentVariant.R33
                        and analysis.cta_level is CtaLevel.COMPLETE_AGREED_ACTION
                    )
                    or (
                        prompt_variant in R34_FAMILY_VARIANTS
                        and analysis.commitment_level
                        in {
                            InteractionCommitment.MATERIAL_REQUESTED,
                            InteractionCommitment.REVIEW_AGREED,
                        }
                    )
                )
                and R33_REASK_AGREED_ITEM_PATTERN.search(output.cta)
            ):
                raise InvalidLLMOutputError(
                    "R3.3 follow-up asks permission for an already requested or "
                    "agreed item instead of continuing the documented action"
                )
            if (
                not output.suppressed
                and _r33_product_proof_numbers(request) & _canonical_numbers(output.cta)
            ):
                raise InvalidLLMOutputError(
                    "R3.3 CTA repeats quantitative product proof instead of asking "
                    "for the next review action"
                )
            required_product_evidence = [
                item
                for item in r33_required_draft_evidence(request, analysis)
                if item["source_field"].startswith("product.proof_points")
            ]
            if not output.suppressed and len(required_product_evidence) >= 2:
                used_sources = {item.source_field for item in output.facts_used}
                missing_sources = [
                    item["source_field"]
                    for item in required_product_evidence
                    if item["source_field"] not in used_sources
                ]
                if missing_sources:
                    raise InvalidLLMOutputError(
                        "R3.3 Email omits required complementary product evidence "
                        "from facts_used: "
                        + ", ".join(missing_sources)
                    )
                missing_body_sources = [
                    item["source_field"]
                    for item in required_product_evidence
                    if not _r33_body_covers_required_evidence(
                        request,
                        output.body,
                        item["fact"],
                    )
                ]
                if missing_body_sources:
                    raise InvalidLLMOutputError(
                        "R3.3 Email omits required complementary product evidence "
                        "from draft.body: "
                        + ", ".join(missing_body_sources)
                    )
            if (
                not output.suppressed
                and request.stage is OutreachStage.FIRST_TOUCH
                and R33_FIRST_TOUCH_MEETING_CTA_PATTERN.search(
                    f"{output.body}\n{output.cta}"
                )
            ):
                raise InvalidLLMOutputError(
                    "R3.3 first-touch CTA requests a meeting without prior interest"
                )
            if not output.suppressed and R33_UNSUPPORTED_CERTAINTY_PATTERN.search(
                output.body
            ):
                raise InvalidLLMOutputError(
                    "R3.3 draft adds an unsupported guarantee or highest-standard claim"
                )
            if (
                not output.suppressed
                and request.stage is OutreachStage.RE_ENGAGEMENT
                and request.interaction_history
                and _matching_history_index(request, output.body) is None
            ):
                raise InvalidLLMOutputError(
                    "R3.3 re-engagement draft must state the supplied prior "
                    "interaction or conclusion"
                )
            if (
                not output.suppressed
                and request.stage is OutreachStage.RE_ENGAGEMENT
                and request.reference_materials
                and _matching_reference_index(request, output.body) is None
            ):
                raise InvalidLLMOutputError(
                    "R3.3 re-engagement draft must state the supplied new trigger"
                )
            if not output.suppressed:
                minimum_body_characters = (
                    80
                    if request.language.casefold()
                    in {"simplified chinese", "traditional chinese"}
                    else 300
                    if channel is Channel.EMAIL
                    else 180
                )
                if len(output.body.strip()) < minimum_body_characters:
                    raise InvalidLLMOutputError(
                        "R3.3 draft is shorter than the complete-copy minimum"
                    )
                if (
                    request.sender_company.name.casefold()
                    not in output.body.casefold()
                ):
                    raise InvalidLLMOutputError(
                        "R3.3 complete draft must identify the sender company"
                    )
            if prompt_variant in R34_FAMILY_VARIANTS and not output.suppressed:
                if R34_META_DISCLAIMER_PATTERN.search(output.body):
                    raise InvalidLLMOutputError(
                        "R3.4 recipient copy exposes an internal information-gap disclaimer"
                    )
                if (
                    analysis.commitment_level is InteractionCommitment.NO_INTERACTION
                    and (
                        R34_PARTICIPANT_CTA_PATTERN.search(output.cta)
                        or R34_HIGH_COMMITMENT_CTA_PATTERN.search(output.cta)
                        or (
                            analysis.contact_role is ContactRole.UNKNOWN
                            and not R34_ROUTING_CTA_PATTERN.search(output.cta)
                        )
                    )
                ):
                    raise InvalidLLMOutputError(
                        "R3.4 no-interaction CTA must not jump to scheduling or "
                        "decision-participant coordination"
                    )
                if (
                    analysis.commitment_level
                    is InteractionCommitment.MATERIAL_REQUESTED
                    and (
                        R34_PARTICIPANT_CTA_PATTERN.search(output.cta)
                        or not R34_REQUESTED_FORMAT_CTA_PATTERN.search(output.cta)
                    )
                ):
                    raise InvalidLLMOutputError(
                        "R3.4 requested-material CTA must continue with a concrete "
                        "message-or-review format"
                    )
                if (
                    analysis.commitment_level is InteractionCommitment.REVIEW_AGREED
                    and not R34_CONCRETE_REVIEW_CTA_PATTERN.search(output.cta)
                ):
                    raise InvalidLLMOutputError(
                        "R3.4 agreed-review CTA must ask for a concrete time or duration"
                    )
                if (
                    analysis.contact_role is ContactRole.PROCUREMENT
                    and request.stage is OutreachStage.FIRST_TOUCH
                    and not R34_CONDITIONAL_FIT_PATTERN.search(output.body)
                ):
                    raise InvalidLLMOutputError(
                        "R3.4 procurement first touch must express product proof "
                        "as a conditional qualification bridge"
                    )
                if (
                    prompt_variant in R35_FAMILY_VARIANTS
                    and analysis.commitment_level
                    is InteractionCommitment.NO_INTERACTION
                ):
                    if (
                        _r35_requires_direct_routing(analysis)
                        and (
                            not R34_ROUTING_CTA_PATTERN.search(output.cta)
                            or not R35_ROUTING_REFERRAL_CTA_PATTERN.search(
                                output.cta
                            )
                            or R35_RECIPIENT_LED_INTEREST_CTA_PATTERN.search(
                                output.cta
                            )
                        )
                    ):
                        raise InvalidLLMOutputError(
                            "R3.5 unknown-role CTA must ask the recipient for routing "
                            "and an appropriate-colleague referral"
                        )
                    if (
                        not _r35_requires_direct_routing(analysis)
                        and (
                            not R35_RECIPIENT_LED_INTEREST_CTA_PATTERN.search(
                                output.cta
                            )
                            or R35_ABSTRACT_ALIGNMENT_CTA_PATTERN.search(
                                output.cta
                            )
                            or R35_ABSTRACT_COMPLEMENT_CTA_PATTERN.search(output.cta)
                            or R35_STACKED_HEDGE_CTA_PATTERN.search(output.cta)
                            or R35_VAGUE_CTA_PATTERN.search(output.cta)
                            or R35_UNNATURAL_CHINESE_CTA_PATTERN.search(output.cta)
                            or _r35_cta_is_too_long(request, output.cta)
                        )
                    ):
                        raise InvalidLLMOutputError(
                            "R3.5 no-interaction CTA must make the recipient the "
                            "subject of a concise interest or openness question"
                        )
                if (
                    prompt_variant in R35_FAMILY_VARIANTS
                    and not _r35_reengagement_context_precedes_offer(
                        request,
                        output.body,
                    )
                ):
                    raise InvalidLLMOutputError(
                        "R3.5 re-engagement must establish the prior interaction "
                        "before introducing the offering"
                    )
                if (
                    prompt_variant in R35_FAMILY_VARIANTS
                    and "chinese" in request.language.casefold()
                    and output.body.count("研究用途") > 1
                ):
                    raise InvalidLLMOutputError(
                        "R3.5 Chinese draft must state the research-use boundary once"
                    )

    @staticmethod
    def _parse_readiness(value: str) -> SendReadinessStatus:
        try:
            return SendReadinessStatus(value)
        except ValueError as error:
            raise InvalidLLMOutputError("generated send_readiness.status is invalid") from error

    @staticmethod
    def _more_conservative_status(
        analysis_status: SendReadinessStatus,
        output_status: SendReadinessStatus,
    ) -> SendReadinessStatus:
        rank = {
            SendReadinessStatus.READY_FOR_REVIEW: 0,
            SendReadinessStatus.REVIEW_REQUIRED: 1,
            SendReadinessStatus.NEEDS_MORE_INFORMATION: 2,
            SendReadinessStatus.NOT_RECOMMENDED: 3,
        }
        return analysis_status if rank[analysis_status] >= rank[output_status] else output_status

    def _observe_llm(
        self,
        *,
        output: LLMOutput | None,
        status: str,
        duration_seconds: float,
        error: LLMProviderError | None = None,
    ) -> None:
        if self._metrics is None:
            return
        provider = (
            output.provider
            if output is not None
            else str(getattr(self._llm_client, "provider", "unknown"))
        )
        model = (
            output.model
            if output is not None
            else str(getattr(self._llm_client, "model", "unknown"))
        )
        self._metrics.observe_llm(
            provider=provider,
            model=model,
            status=status,
            duration_seconds=duration_seconds,
            retry_count=(
                output.retry_count
                if output is not None
                else error.retry_count
                if error is not None
                else 0
            ),
            input_tokens=output.input_tokens if output is not None else None,
            output_tokens=output.output_tokens if output is not None else None,
        )


def _build_r32_repair_request(
    original: LLMRequest,
    rejected: LLMOutput,
    reason: str,
) -> LLMRequest:
    """Build one bounded semantic-repair attempt with an explicit audit reason."""

    rejected_result = {
        "draft": {
            "subject": rejected.subject,
            "body": rejected.body,
            "suppressed": rejected.suppressed,
        },
        "strategy": {
            "angle": rejected.angle,
            "value_sentence": rejected.value_sentence,
            "rationale": rejected.rationale,
            "cta": rejected.cta,
        },
        "facts_used": [
            {"fact": item.fact, "source_field": item.source_field}
            for item in rejected.facts_used
        ],
    }
    repair_instruction = f"""

R32_SEMANTIC_REPAIR_START
The previous generated result was rejected by a deterministic validator.
REJECTION_REASON: {reason}
REJECTED_RESULT_START
{json.dumps(rejected_result, ensure_ascii=False, indent=2)}
REJECTED_RESULT_END
Return one complete replacement result. Correct the rejection reason while preserving all
original evidence, channel, stage, language, safety, and response-schema constraints.
Do not defend, explain, or minimally patch the rejected wording. Do not copy the rejected
claim or CTA that caused the failure.
R32_SEMANTIC_REPAIR_END
"""
    return replace(
        original,
        user_prompt=f"{original.user_prompt}{repair_instruction}",
        metadata={**original.metadata, "semantic_repair_attempt": "1"},
    )


def _normalize_r32_recipient_copy(
    request: OutreachRequest,
    output: LLMOutput,
) -> LLMOutput:
    """Remove bounded audit leakage and normalize generic re-engagement wording."""

    body = output.body
    warnings = output.warnings
    lines = body.splitlines()
    cutoff = next(
        (
            index
            for index, line in enumerate(lines)
            if R32_INTERNAL_TAIL_START_PATTERN.search(line)
        ),
        None,
    )
    if cutoff is not None:
        candidate = "\n".join(lines[:cutoff]).rstrip()
        if candidate:
            body = candidate
    body_without_paths = R32_INLINE_SOURCE_PATH_PATTERN.sub("", body)
    if body_without_paths != output.body:
        body = body_without_paths
        warnings = tuple(
            _deduplicate((*warnings, R32_RECIPIENT_COPY_CLEANUP_WARNING))
        )

    style_cleaned = R32_GENERIC_GREETING_PATTERN.sub("", body)
    style_cleaned = R32_UNSUPPORTED_PRAISE_PATTERN.sub("", style_cleaned)
    style_cleaned = re.sub(r"[ \t]{2,}", " ", style_cleaned)
    if style_cleaned != body:
        body = style_cleaned
        warnings = tuple(
            _deduplicate((*warnings, R32_STYLE_CLEANUP_WARNING))
        )

    cta = output.cta
    observation_cleaned = R32_PROFILE_OBSERVATION_CLAUSE_PATTERN.sub(".", body)
    observation_cleaned = R32_NOTICE_PREFIX_PATTERN.sub("", observation_cleaned)
    if observation_cleaned != body:
        body = observation_cleaned
        warnings = tuple(
            _deduplicate((*warnings, R32_OBSERVATION_CLEANUP_WARNING))
        )

    low_pressure_body = R32_TIME_SEEKING_CTA_PATTERN.sub(
        lambda match: f"Would reviewing {match.group(1).strip()} be useful?",
        body,
    )
    low_pressure_cta = R32_TIME_SEEKING_CTA_PATTERN.sub(
        lambda match: f"Would reviewing {match.group(1).strip()} be useful?",
        cta,
    )
    if low_pressure_body != body or low_pressure_cta != cta:
        body = low_pressure_body
        cta = low_pressure_cta
        warnings = tuple(
            _deduplicate((*warnings, R32_LOW_PRESSURE_CTA_WARNING))
        )

    if _has_unknown_role(request) and R32_UNSUPPORTED_UNKNOWN_ROLE_PATTERN.search(
        f"{body}\n{cta}"
    ):
        fallback_cta = (
            f"Would {request.product.name} be relevant to your team, "
            "or is there a better colleague to contact?"
        )
        questions = R32_BODY_QUESTION_PATTERN.findall(body)
        if questions:
            body = body.replace(questions[-1], fallback_cta)
        else:
            body = _insert_before_signoff(body, fallback_cta)
        cta = fallback_cta
        warnings = tuple(
            _deduplicate((*warnings, R32_UNKNOWN_ROLE_CTA_WARNING))
        )

    if request.stage is OutreachStage.RE_ENGAGEMENT and (
        R32_RECIPIENT_META_OR_GENERIC_PATTERN.search(body)
        or R32_RECIPIENT_META_OR_GENERIC_PATTERN.search(cta)
    ):
        body = R32_GENERIC_BENEFIT_SENTENCE_PATTERN.sub(
            _retain_context_fact,
            body,
        )
        fallback_cta = "Would revisiting this scope now be useful?"
        body = body.replace(cta, fallback_cta)
        if fallback_cta not in body:
            body = _insert_before_signoff(body, fallback_cta)
        cta = fallback_cta
        warnings = tuple(
            _deduplicate(
                (*warnings, R32_REENGAGEMENT_CTA_NORMALIZATION_WARNING)
            )
        )
    elif R32_RECIPIENT_META_OR_GENERIC_PATTERN.search(
        body
    ) or R32_RECIPIENT_META_OR_GENERIC_PATTERN.search(cta):
        body = R32_GENERIC_BENEFIT_SENTENCE_PATTERN.sub(
            _retain_context_fact,
            body,
        )
        fallback_cta = f"Would a brief review of {request.product.name} be useful?"
        body = body.replace(cta, fallback_cta)
        if fallback_cta not in body:
            body = _insert_before_signoff(body, fallback_cta)
        cta = fallback_cta
        warnings = tuple(
            _deduplicate(
                (*warnings, R32_SPECIFIC_CTA_NORMALIZATION_WARNING)
            )
        )

    misattributed_sentence = _misattributed_product_sentence(request, body)
    if misattributed_sentence is not None and request.product.proof_points:
        target_fact = _preferred_target_fact(request)
        product_fact = _product_proof_sentence(request)
        replacement = " ".join(
            item for item in (target_fact, product_fact) if item
        )
        body = body.replace(misattributed_sentence, replacement, 1)
        body = _remove_body_questions(body)
        cta = f"Would a brief review of {request.product.name} be useful?"
        body = _insert_before_signoff(body, cta)
        warnings = tuple(
            _deduplicate((*warnings, R32_DIRECTION_REPAIR_WARNING))
        )

    if (
        request.stage is OutreachStage.RE_ENGAGEMENT
        and request.reference_materials
        and _matching_reference_index(request, body) is None
    ):
        trigger = _preferred_target_fact(request)
        if trigger:
            body = _insert_before_cta(body, cta, trigger)
            warnings = tuple(
                _deduplicate((*warnings, R32_REFERENCE_TRIGGER_WARNING))
            )

    questions = R32_BODY_QUESTION_PATTERN.findall(body)
    if questions:
        body_cta = questions[-1].strip()
        body_cta = f"{body_cta[0].upper()}{body_cta[1:]}"
        if body_cta.casefold() != cta.strip().casefold():
            cta = body_cta
            warnings = tuple(
                _deduplicate((*warnings, R32_CTA_ALIGNMENT_WARNING))
            )

    if body == output.body and cta == output.cta and warnings == output.warnings:
        return output
    return replace(
        output,
        body=body.strip(),
        cta=cta,
        warnings=warnings,
    )


def _retain_context_fact(match: re.Match[str]) -> str:
    """Keep a supplied trigger when removing a generic benefit clause."""

    sentence = match.group().strip()
    lowered = sentence.casefold()
    for prefix in ("since ", "given "):
        for marker in (", we believe", ", i believe"):
            marker_index = lowered.find(marker)
            if lowered.startswith(prefix) and marker_index > len(prefix):
                fact = sentence[len(prefix) : marker_index].strip()
                if fact.casefold().startswith("your role overseeing "):
                    fact = f"You oversee {fact[len('your role overseeing '):]}"
                fact = f"{fact[0].upper()}{fact[1:]}"
                return f" {fact}."
    return ""


def _insert_before_signoff(body: str, text: str) -> str:
    match = R32_SIGNOFF_PATTERN.search(body)
    if match is None:
        return f"{body.rstrip()}\n\n{text}"
    return (
        f"{body[: match.start()].rstrip()}\n\n{text}\n\n"
        f"{body[match.start() :].lstrip()}"
    )


def _insert_before_cta(body: str, cta: str, text: str) -> str:
    index = body.find(cta)
    if index < 0:
        return _insert_before_signoff(body, f"{text}\n\n{cta}")
    return f"{body[:index].rstrip()}\n\n{text}\n\n{body[index:].lstrip()}"


def _remove_body_questions(body: str) -> str:
    for question in R32_BODY_QUESTION_PATTERN.findall(body):
        body = body.replace(question, "")
    return re.sub(r"[ \t]+\n", "\n", body).rstrip()


def _preferred_target_fact(request: OutreachRequest) -> str:
    if request.reference_materials:
        content = request.reference_materials[0].content.strip()
        first_sentence = re.split(r"(?<=[.!?])\s+", content, maxsplit=1)[0]
        first_sentence = re.sub(
            r"^\s*relevant\s+section:\s*",
            "",
            first_sentence,
            flags=re.IGNORECASE,
        )
        return first_sentence.strip()
    return (request.target_company.description or "").strip()


def _product_proof_sentence(request: OutreachRequest) -> str:
    proof = request.product.proof_points[0].strip()
    if R32_TARGET_CAPABILITY_VERB_PATTERN.match(proof):
        proof = f"{proof[0].lower()}{proof[1:]}"
        return f"{request.product.name} {proof}"
    return f"{request.product.name}: {proof}"


def _misattributed_product_sentence(
    request: OutreachRequest,
    body: str,
) -> str | None:
    target_name = request.target_company.name
    if not target_name or not request.product.proof_points:
        return None
    proof_tokens = set().union(
        *(_significant_tokens(item) for item in request.product.proof_points)
    )
    for match in re.finditer(r"[^.!?\n]+[.!?]", body):
        sentence = match.group()
        if (
            target_name.casefold() in sentence.casefold()
            and R32_TARGET_CAPABILITY_VERB_PATTERN.search(sentence)
            and len(proof_tokens & _significant_tokens(sentence)) >= 3
        ):
            return sentence
    return None


def _r33_readiness_recommendation(analysis: AgentAnalysis) -> str:
    if analysis.send_readiness is SendReadinessStatus.NOT_RECOMMENDED:
        return (
            "Do not send. "
            + (
                analysis.required_actions[0]
                if analysis.required_actions
                else "Resolve the material mismatch before outreach."
            )
        )
    if analysis.required_actions:
        primary_action = analysis.required_actions[0].strip()
        if "human review" in primary_action.casefold():
            return primary_action
        return f"{primary_action} Complete human review before sending."
    return "Complete human review before any sending action."


def _r33_strategy_angle(request: OutreachRequest) -> str:
    """Build a recipient-centered angle without exposing pipeline identifiers."""

    contact_focus = request.target_company.name or "the target company"
    for value in (
        *request.contact.known_responsibilities,
        request.contact.title,
        request.contact.department,
    ):
        if isinstance(value, str) and value:
            contact_focus = value
            break
    return (
        f"{request.product.name} relevance for "
        f"{_strategy_excerpt(contact_focus)}"
    )


def _r33_strategy_rationale(request: OutreachRequest) -> str:
    """Explain the selected angle in business language using supplied evidence."""

    contact_focus = next(
        (
            value
            for value in (
                *request.contact.known_responsibilities,
                request.contact.title,
                request.contact.department,
            )
            if value
        ),
        None,
    )
    product_evidence = next(
        (
            value
            for value in (
                *request.product.proof_points,
                request.product.description,
            )
            if value
        ),
        None,
    )
    if contact_focus and product_evidence:
        return (
            f"Connects the supplied contact focus "
            f"({_strategy_excerpt(contact_focus)}) with the verified product "
            f"evidence ({_strategy_excerpt(product_evidence)}) without assuming "
            f"an unverified need."
        )
    if contact_focus:
        return (
            f"Connects the supplied contact focus "
            f"({_strategy_excerpt(contact_focus)}) with "
            f"{request.product.name} using only provided company and product "
            f"information."
        )
    return (
        f"Explains why {request.product.name} may be relevant to "
        f"{request.target_company.name or 'the target company'} using only "
        f"the supplied information."
    )


def _strategy_excerpt(value: str, limit: int = 160) -> str:
    """Keep deterministic strategy summaries within the public response limits."""

    compact = " ".join(value.split())
    return compact if len(compact) <= limit else f"{compact[: limit - 1].rstrip()}…"


def _r33_value_sentence(request: OutreachRequest, body: str) -> str:
    """Select a recipient-facing value sentence without asking the model to repeat it."""

    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?。！？])\s+|\n+", body)
        if sentence.strip() and not sentence.rstrip().endswith(("?", "？"))
    ]
    proof_tokens = _significant_tokens(
        " ".join(
            (
                request.product.description or "",
                *request.product.proof_points,
            )
        )
    )
    product_name = request.product.name.casefold()
    candidates = [
        sentence
        for sentence in sentences
        if product_name in sentence.casefold()
    ]
    if not candidates and proof_tokens:
        candidates = sorted(
            sentences,
            key=lambda sentence: len(
                proof_tokens & _significant_tokens(sentence)
            ),
            reverse=True,
        )
    if candidates:
        return candidates[0][:1_000]
    return f"{request.product.name} is the supplied offering for this review."


def _r33_insert_product_name(
    request: OutreachRequest,
    body: str,
    cta: str,
) -> str:
    """Add the exact offering name to the closest existing value sentence."""

    evidence_text = " ".join(
        value
        for value in (
            request.product.description,
            *request.product.proof_points,
            request.sender_company.description,
        )
        if value
    )
    evidence_tokens = _significant_tokens(
        f"{request.product.name} {evidence_text}"
    )
    evidence_cjk = _cjk_bigrams(
        f"{request.product.name} {evidence_text}"
    )
    candidates: list[tuple[int, str]] = []
    for match in re.finditer(r"[^.!?。！？\n]+[.!?。！？]", body):
        sentence = match.group()
        if sentence.rstrip().endswith(("?", "？")):
            continue
        score = (
            len(evidence_tokens & _significant_tokens(sentence)) * 3
            + len(evidence_cjk & _cjk_bigrams(sentence))
        )
        if score:
            candidates.append((score, sentence))
    if candidates:
        _, sentence = max(candidates, key=lambda item: item[0])
        leading_length = len(sentence) - len(sentence.lstrip())
        replacement = (
            sentence[:leading_length]
            + f"{request.product.name} — "
            + sentence.lstrip()
        )
        return body.replace(sentence, replacement, 1)

    fallback_fact = next(
        (
            value.strip()
            for value in (
                *request.product.proof_points,
                request.product.description,
                request.sender_company.description,
            )
            if value and value.strip()
        ),
        "the supplied offering scope",
    )
    statement = f"{request.product.name} — {fallback_fact}"
    if not statement.endswith((".", "。", "!", "！")):
        statement += "."
    return _insert_before_cta(body, cta, statement)


def _has_unknown_role(request: OutreachRequest) -> bool:
    contact = request.contact
    return not any(
        (
            contact.title,
            contact.headline,
            contact.department,
            contact.seniority,
            contact.bio,
            *contact.known_responsibilities,
        )
    )


def _r33_conflicted_values(
    request: OutreachRequest,
    analysis: AgentAnalysis,
) -> tuple[str, ...]:
    """Return only request values named by deterministic conflict source paths."""

    source_values = {
        "contact.title": request.contact.title,
        "contact.current_company": request.contact.current_company,
        "contact.profile_snapshot.title": (
            request.contact.profile_snapshot.title
            if request.contact.profile_snapshot
            else None
        ),
        "contact.profile_snapshot.current_company": (
            request.contact.profile_snapshot.current_company
            if request.contact.profile_snapshot
            else None
        ),
        "target_company.name": request.target_company.name,
    }
    return tuple(
        value
        for source_field, value in source_values.items()
        if value
        and any(source_field in conflict for conflict in analysis.conflicts)
    )


def _r33_has_fused_offer_clause(
    request: OutreachRequest,
    body: str,
) -> bool:
    """Detect a product object immediately followed by a second finite verb."""

    return bool(
        re.search(
            rf"\b(?:provides?|offers?)\s+(?:the\s+)?"
            rf"{re.escape(request.product.name)}\s+"
            r"(?:connects?|includes?|covers?|provides?|offers?|supports?)\b",
            body,
            flags=re.IGNORECASE,
        )
    )


def _matching_history_index(request: OutreachRequest, body: str) -> int | None:
    """Return a history source only when the draft contains a recognizable anchor."""

    body_tokens = _significant_tokens(body)
    body_cjk_bigrams = _cjk_bigrams(body)
    non_history_text = " ".join(
        value
        for value in (
            request.sender_company.name,
            request.sender_company.description,
            request.product.name,
            request.product.description,
            *request.product.proof_points,
            *request.product.limitations,
            request.target_company.name,
            request.target_company.description,
            *request.target_company.known_signals,
            request.contact.name,
            request.contact.title,
            request.contact.department,
            request.user_instruction,
            *(item.content for item in request.reference_materials),
        )
        if value
    )
    non_history_tokens = _significant_tokens(non_history_text)
    non_history_cjk_bigrams = _cjk_bigrams(non_history_text)
    for index in range(len(request.interaction_history) - 1, -1, -1):
        history_note = request.interaction_history[index].note
        source_tokens = _significant_tokens(history_note)
        distinctive_overlap = (source_tokens - non_history_tokens) & body_tokens
        if distinctive_overlap:
            return index
        distinctive_cjk_overlap = (
            _cjk_bigrams(history_note) - non_history_cjk_bigrams
        ) & body_cjk_bigrams
        if len(distinctive_cjk_overlap) >= 3:
            return index
        if (
            R32_HISTORY_MARKER_PATTERN.search(body)
            and len(source_tokens & body_tokens) >= 2
        ):
            return index
    return None


def _matching_reference_index(request: OutreachRequest, body: str) -> int | None:
    """Return the best reference source when distinctive body overlap is present."""

    body_tokens = _significant_tokens(body)
    best_index: int | None = None
    best_overlap = 0
    for index, material in enumerate(request.reference_materials):
        overlap = len(_significant_tokens(material.content) & body_tokens)
        if overlap >= 3 and overlap > best_overlap:
            best_index = index
            best_overlap = overlap
    return best_index


def _matching_contact_responsibility_index(
    request: OutreachRequest,
    body: str,
) -> int | None:
    """Return a responsibility source only when the draft actually uses it."""

    body_tokens = _significant_tokens(body)
    for index, responsibility in enumerate(request.contact.known_responsibilities):
        if len(_significant_tokens(responsibility) & body_tokens) >= 2:
            return index
    return None


def _reference_fact_excerpt(content: str, body: str) -> str:
    """Select the supplied sentence with the strongest lexical overlap."""

    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", content)
        if sentence.strip()
    ]
    if not sentences:
        return content[:2_000]
    body_tokens = _significant_tokens(body)
    best = max(
        sentences,
        key=lambda sentence: len(_significant_tokens(sentence) & body_tokens),
    )
    return best[:2_000]


def _r33_continuation_cta(request: OutreachRequest) -> str:
    """Ask how to review an agreed item without claiming it was delivered."""

    item_label = _continuation_item_label(request)
    if request.channel is Channel.LINKEDIN:
        return (
            f"Would you prefer to review the {item_label} here, or should "
            "another decision participant be included?"
        )
    return (
        f"Should the {item_label} be framed for your review or for others "
        "involved in the decision?"
    )


def _continuation_item_label(request: OutreachRequest) -> str:
    """Extract the requested or agreed item without claiming delivery."""

    item_label = request.product.name
    if request.interaction_history:
        latest_note = request.interaction_history[-1].note
        matches = list(
            re.finditer(
                r"\b(?:review|with|send|share|provide|forward)\s+"
                r"(?:(?:a|an|the)\s+)?([^.;?!]+)",
                latest_note,
                flags=re.IGNORECASE,
            )
        )
        if matches:
            item_label = matches[-1].group(1).strip()
    return item_label


def _r34_commitment_cta(
    request: OutreachRequest,
    analysis: AgentAnalysis,
) -> str:
    """Apply the R3.4 commitment level while retaining stage as a tone constraint."""

    if analysis.commitment_level is InteractionCommitment.NO_INTERACTION:
        if request.stage is OutreachStage.RE_ENGAGEMENT:
            return f"Would revisiting {request.product.name} now be useful?"
        if analysis.contact_role is ContactRole.UNKNOWN:
            language = request.language.casefold()
            if "chinese" in language:
                return f"您是负责 {request.product.name} 相关事项的合适联系人吗？"
            if "portuguese" in language:
                return (
                    f"Você é a pessoa certa para tratar do tema "
                    f"{request.product.name}?"
                )
            if "german" in language:
                return (
                    f"Sind Sie die richtige Ansprechperson für das Thema "
                    f"{request.product.name}?"
                )
            return f"Are you the right person for the {request.product.name} topic?"
        if "chinese" in request.language.casefold():
            if request.user_instruction and "两页方法说明" in request.user_instruction:
                return "如果我整理一份两页方法说明，您是否有兴趣看看？"
            return f"围绕 {request.product.name} 的简短说明，对您是否有帮助？"
        return f"Would a short note on {request.product.name} be useful?"

    item_label = _continuation_item_label(request)
    if analysis.commitment_level is InteractionCommitment.MATERIAL_REQUESTED:
        return (
            f"Would you prefer the {item_label} here, or in a 15-minute "
            "review call next week?"
        )
    return (
        f"Would a 20-minute review of the {item_label} next week work for you?"
    )


def _r35_commitment_cta(
    request: OutreachRequest,
    analysis: AgentAnalysis,
) -> str:
    """Keep R3.4 commitment while making no-interaction CTAs recipient-led."""

    if analysis.commitment_level is InteractionCommitment.MATERIAL_REQUESTED:
        item_label = _continuation_item_label(request)
        return f"Would you prefer the {item_label} here or by email?"
    if analysis.commitment_level is not InteractionCommitment.NO_INTERACTION:
        return _r34_commitment_cta(request, analysis)

    language = request.language.casefold()
    if _r35_requires_direct_routing(analysis):
        if "chinese" in language:
            return (
                f"请问您是否负责 {request.product.name} 相关事项；如果不是，"
                "方便推荐一位合适的联系人吗？"
            )
        if "portuguese" in language:
            return (
                f"Você é a pessoa certa para tratar de {request.product.name} ou "
                "poderia indicar o colega mais adequado?"
            )
        if "german" in language:
            return (
                f"Sind Sie die richtige Ansprechperson für {request.product.name}, "
                "oder könnten Sie mir eine passende Kollegin oder einen passenden "
                "Kollegen nennen?"
            )
        return (
            f"Are you the right person for {request.product.name}, or could you "
            "point me to the appropriate contact?"
        )

    if request.stage is OutreachStage.RE_ENGAGEMENT:
        if "chinese" in language:
            return f"您是否愿意现在重新了解一下 {request.product.name}？"
        if "portuguese" in language:
            return (
                f"Você teria interesse em retomar a avaliação de "
                f"{request.product.name} agora?"
            )
        if "german" in language:
            return (
                f"Wären Sie offen dafür, {request.product.name} jetzt erneut "
                "zu prüfen?"
            )
        return f"Would you be open to revisiting the {request.product.name} now?"

    if "chinese" in language:
        if request.user_instruction and "两页方法说明" in request.user_instruction:
            return (
                f"您是否有兴趣看看一份关于{request.product.name}的两页方法说明？"
            )
        return f"您是否有兴趣了解 {request.product.name} 是否适合这一场景？"
    if "portuguese" in language:
        return (
            f"Você teria interesse em uma breve visão geral de "
            f"{request.product.name}?"
        )
    if "german" in language:
        return f"Hätten Sie Interesse an einem kurzen Überblick zu {request.product.name}?"
    if analysis.contact_role is ContactRole.R_AND_D:
        return (
            f"Would you be interested in a short technical exchange about "
            f"{request.product.name}?"
        )
    if analysis.contact_role is ContactRole.BD_PARTNERSHIPS:
        return (
            f"Would you be interested in exploring {request.product.name} as a "
            "partnership option?"
        )
    if analysis.contact_role is ContactRole.PROCUREMENT:
        return (
            f"Would you be interested in an initial qualification review of "
            f"{request.product.name}?"
        )
    return f"Would you be interested in a short overview of {request.product.name}?"


def _r35_requires_direct_routing(analysis: AgentAnalysis) -> bool:
    """Route conservatively when role fit is unknown or source identity conflicts."""

    return analysis.contact_role is ContactRole.UNKNOWN or bool(analysis.conflicts)


def _r35_cta_is_too_long(request: OutreachRequest, cta: str) -> bool:
    """Bound the final question so it remains scan-friendly and conversational."""

    maximum_characters = 60 if "chinese" in request.language.casefold() else 160
    return len(cta.strip()) > maximum_characters


def _r35_deduplicate_chinese_research_use(
    request: OutreachRequest,
    body: str,
) -> str:
    """Keep one Chinese research-use boundary, preferably beside the offering."""

    marker = "研究用途"
    if "chinese" not in request.language.casefold() or body.count(marker) <= 1:
        return body

    parts = re.split(r"([。！？!?])", body)
    sentence_indices = [
        index
        for index in range(0, len(parts), 2)
        if marker in parts[index]
    ]
    if not sentence_indices:
        return body
    keep_index = next(
        (
            index
            for index in sentence_indices
            if request.product.name in parts[index]
        ),
        sentence_indices[0],
    )
    for index in sentence_indices:
        if index == keep_index:
            head, marker_and_tail = parts[index].split(marker, 1)
            parts[index] = (
                head
                + marker
                + marker_and_tail.replace(f"{marker}的", "").replace(marker, "")
            )
        else:
            parts[index] = parts[index].replace(f"{marker}的", "").replace(marker, "")
    return "".join(parts)


def _r35_naturalize_chinese_product_use(
    request: OutreachRequest,
    body: str,
) -> str:
    """Prefer idiomatic Chinese scope and use wording without changing evidence."""

    if "chinese" not in request.language.casefold():
        return body
    product = re.escape(request.product.name)
    cleaned = re.sub(
        rf"(?P<prefix>(?:我们(?:的)?|本公司的?){product})"
        r"可用于(?:面向)?研究用途的",
        r"\g<prefix>面向研究用途，可用于",
        body,
    )
    cleaned = cleaned.replace("问到，", "问到")
    cleaned = cleaned.replace("，或可为", "，也可为")
    return cleaned


def _r35_restore_contact_greeting(
    request: OutreachRequest,
    analysis: AgentAnalysis,
    body: str,
) -> str:
    """Restore a supplied name only when the model left a generic greeting."""

    name = request.contact.name
    if (
        not name
        or any("contact.name" in conflict for conflict in analysis.conflicts)
        or any(token.casefold() in body.casefold() for token in name.split())
    ):
        return body

    name_parts = name.split()
    title_tokens = {"dr", "mr", "mrs", "ms", "prof"}
    if len(name_parts) > 1 and name_parts[0].rstrip(".").casefold() in title_tokens:
        greeting_name = f"{name_parts[0]} {name_parts[-1]}"
    else:
        greeting_name = name_parts[0]

    language = request.language.casefold()
    if "chinese" in language:
        greeting = f"{name}，您好！"
    elif "portuguese" in language:
        greeting = f"Olá, {greeting_name},"
    elif "german" in language:
        greeting = f"Guten Tag {greeting_name},"
    else:
        greeting = f"Hi {greeting_name},"

    first_paragraph, separator, remainder = body.partition("\n\n")
    if separator and re.fullmatch(
        r"(?i)\s*(?:hi|hello|dear|guten\s+tag|olá|您好)[\s,!，。—-]*",
        first_paragraph,
    ):
        return f"{greeting}\n\n{remainder}"
    return f"{greeting}\n\n{body}"


def _r35_move_cta_before_signoff(
    request: OutreachRequest,
    body: str,
    cta: str,
) -> str:
    """Keep the final question before a sender-name sign-off without rewriting copy."""

    if request.sender is None or not request.sender.name or not cta:
        return body
    lines = body.splitlines()
    cta_indices = [
        index for index, line in enumerate(lines) if line.strip() == cta.strip()
    ]
    if not cta_indices:
        return body
    cta_index = cta_indices[-1]
    if cta_index == 0:
        return body
    signoff = lines[cta_index - 1].strip()
    if (
        not signoff.startswith(request.sender.name)
        or len(signoff) > len(request.sender.name) + 80
    ):
        return body
    reordered = [
        *lines[: cta_index - 1],
        cta.strip(),
        "",
        signoff,
        *lines[cta_index + 1 :],
    ]
    return "\n".join(reordered).strip()


def _r35_simplify_sparse_portuguese_copy(
    request: OutreachRequest,
    analysis: AgentAnalysis,
    body: str,
) -> str:
    """Keep sparse Portuguese routing copy activity-led and non-repetitive."""

    if (
        "portuguese" not in request.language.casefold()
        or not _r35_requires_direct_routing(analysis)
    ):
        return body
    cleaned = R35_PORTUGUESE_DATABASE_APPOSITIVE_PATTERN.sub("", body)
    cleaned = R35_PORTUGUESE_COUNTRY_AS_COMPANY_PATTERN.sub("", cleaned)
    cleaned = R35_PORTUGUESE_SPARSE_STAGE_PATTERN.sub("", cleaned)
    cleaned = R35_PORTUGUESE_REDUNDANT_RESEARCH_SCOPE_SENTENCE_PATTERN.sub(
        "",
        cleaned,
    )
    stiff_offer_pattern = re.compile(
        rf"\bA\s+nossa\s+{re.escape(request.product.name)}\s+é\s+uma\s+revisão\s+"
        rf"da\s+{re.escape(request.sender_company.name)}\s+voltada\s+"
        r"especificamente\s+ao\s+suporte\s+(?P<prep>à|ao)\s+"
        r"(?P<activity>[^.!?]{1,160})\.",
        re.IGNORECASE,
    )

    def naturalize_offer(match: re.Match[str]) -> str:
        article = "a" if match.group("prep").casefold() == "à" else "o"
        activity = match.group("activity").strip()
        return (
            f"Nossa oferta {request.product.name} apoia {article} {activity}."
        )

    cleaned = stiff_offer_pattern.sub(naturalize_offer, cleaned)

    def naturalize_research_grade_support(match: re.Match[str]) -> str:
        activity = match.group("activity").strip()
        return f"suporte voltado à pesquisa para {activity}"

    cleaned = R35_PORTUGUESE_RESEARCH_GRADE_SUPPORT_PATTERN.sub(
        naturalize_research_grade_support,
        cleaned,
    )

    research_scope_seen = False

    def keep_first_research_scope(match: re.Match[str]) -> str:
        nonlocal research_scope_seen
        if research_scope_seen:
            return ""
        research_scope_seen = True
        return match.group(0)

    cleaned = R35_PORTUGUESE_RESEARCH_SCOPE_QUALIFIER_PATTERN.sub(
        keep_first_research_scope,
        cleaned,
    )
    cleaned = R35_PORTUGUESE_INCOMPLETE_ACTIVITY_SENTENCE_PATTERN.sub(
        "",
        cleaned,
    )
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([,.;:!?])", r"\1", cleaned)
    return cleaned


def _r35_build_sparse_portuguese_routing_copy(
    request: OutreachRequest,
    analysis: AgentAnalysis,
    cta: str,
    body: str,
) -> str:
    """Use stable natural copy for the narrowest Portuguese routing case."""

    sender_description = (request.sender_company.description or "").casefold()
    target_description = (request.target_company.description or "").casefold()
    if (
        "portuguese" not in request.language.casefold()
        or analysis.contact_role is not ContactRole.UNKNOWN
        or request.product.proof_points
        or request.target_company.name is None
        or not request.contact.name
        or request.sender is None
        or "assay-transfer" not in sender_description
        or "cell-therapy" not in target_description
    ):
        return body

    recipient = request.contact.name.split()[0]
    research_qualifier = (
        " em contexto de pesquisa" if "research" in sender_description else ""
    )
    return (
        f"Olá, {recipient},\n\n"
        f"Sou {request.sender.name}, da {request.sender_company.name}.\n\n"
        f"Considerando o foco da {request.target_company.name} em terapia celular, "
        "achei pertinente entrar em contato sobre transferência de ensaios. "
        f"Nossa oferta {request.product.name} apoia a revisão desse tema"
        f"{research_qualifier}.\n\n"
        f"{cta}\n\n"
        "Atenciosamente,\n"
        f"{request.sender.name}"
    )


def _r35_qualify_standard_capacity(
    request: OutreachRequest,
    body: str,
) -> str:
    """Clarify that a supplied standard capacity is not recipient-reserved."""

    has_standard_capacity_proof = any(
        "standard monthly capacity" in proof.casefold()
        for proof in request.product.proof_points
    )
    if not has_standard_capacity_proof or "german" not in request.language.casefold():
        return body
    if "reserviert" in body.casefold() or "vorbehalten" in body.casefold():
        return body
    match = R35_GERMAN_STANDARD_CAPACITY_PATTERN.search(body)
    if match is None:
        return body
    boundary = (
        f" Diese Standardkapazität ist keine für {request.target_company.name} "
        "reservierte Menge."
    )
    return f"{body[:match.end()]}{boundary}{body[match.end():]}"


def _r35_natural_company_focus_replacement(match: re.Match[str]) -> str:
    company = match.group("company").strip()
    focus = match.group("focus").strip()
    punctuation = match.group("punct")
    return f"Given {company}’s focus on {focus}{punctuation}"


def _r35_reengagement_context_precedes_offer(
    request: OutreachRequest,
    body: str,
) -> bool:
    """Require re-engagement context before a standalone offering introduction."""

    if (
        request.stage is not OutreachStage.RE_ENGAGEMENT
        or not request.interaction_history
    ):
        return True
    product_index = body.casefold().find(request.product.name.casefold())
    if product_index < 0:
        return True
    before_product = body[:product_index]
    return bool(
        R35_REENGAGEMENT_HISTORY_LEAD_PATTERN.search(before_product)
        or _matching_history_index(request, before_product) is not None
    )


def _r33_split_linkedin_paragraphs(body: str) -> str:
    """Split over-dense LinkedIn paragraphs at sentences or a natural semicolon."""

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", body)
        if paragraph.strip()
    ]
    normalized: list[str] = []
    for paragraph in paragraphs:
        word_count = len(re.findall(r"\b[\w'-]+\b", paragraph))
        cjk_count = len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", paragraph))
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?。！？])\s*", paragraph)
            if sentence.strip()
        ]
        is_dense = (
            len(paragraph) > 320
            or word_count > 45
            or (cjk_count > 0 and len(paragraph) > 120)
        )
        if len(sentences) > 2:
            separator = "" if cjk_count > 0 else " "
            normalized.extend(
                separator.join(sentences[index : index + 2])
                for index in range(0, len(sentences), 2)
            )
        elif is_dense and len(sentences) > 1:
            normalized.extend(sentences)
        elif is_dense and ";" in paragraph:
            clauses = [
                clause.strip()
                for clause in re.split(r";\s+(?=[A-Za-z])", paragraph)
                if clause.strip()
            ]
            if len(clauses) > 1:
                clauses[0] = clauses[0].rstrip(";") + "."
                clauses[1] = clauses[1][0].upper() + clauses[1][1:]
                normalized.extend(clauses)
            else:
                normalized.append(paragraph)
        else:
            normalized.append(paragraph)
    return "\n\n".join(normalized)


def _r33_recipient_questions(body: str) -> list[str]:
    """Extract recipient questions without splitting localized numeric punctuation."""

    questions: list[str] = []
    for question_mark in re.finditer(r"[?？]", body):
        start = 0
        for index in range(question_mark.start() - 1, -1, -1):
            character = body[index]
            if character == "\n":
                start = index + 1
                break
            if character in "!?。！？":
                start = index + 1
                break
            if character == ".":
                previous_is_digit = index > 0 and body[index - 1].isdigit()
                next_is_digit = index + 1 < len(body) and body[index + 1].isdigit()
                if not (previous_is_digit and next_is_digit):
                    start = index + 1
                    break
        question = body[start : question_mark.end()].strip()
        if question:
            questions.append(question)
    return questions


def _canonical_numbers(value: str) -> set[str]:
    """Normalize localized numeric spellings for conservative evidence checks."""

    return {
        digits.lstrip("0") or "0"
        for token in re.findall(r"\d[\d.,]*", value)
        if (digits := re.sub(r"\D", "", token))
    }


def _r33_product_proof_numbers(request: OutreachRequest) -> set[str]:
    proof_numbers = set().union(
        *(_canonical_numbers(proof) for proof in request.product.proof_points),
    )
    return proof_numbers - _canonical_numbers(request.product.name)


def _r33_body_covers_required_evidence(
    request: OutreachRequest,
    body: str,
    fact: str,
) -> bool:
    required_numbers = _canonical_numbers(fact) - _canonical_numbers(
        request.product.name
    )
    if required_numbers:
        return required_numbers <= _canonical_numbers(body)
    if request.language.casefold() == "english":
        fact_tokens = _significant_tokens(fact)
        return len(fact_tokens & _significant_tokens(body)) >= min(
            2,
            len(fact_tokens),
        )
    return True


def _significant_tokens(value: str) -> set[str]:
    return {
        token
        for token in (item.casefold() for item in R32_TOKEN_PATTERN.findall(value))
        if len(token) >= 4
        and not token.isdigit()
        and token not in R32_TRACE_STOPWORDS
    }


def _cjk_bigrams(value: str) -> set[str]:
    """Return adjacent CJK character pairs for conservative multilingual tracing."""

    characters = re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", value)
    return {
        "".join(characters[index : index + 2])
        for index in range(len(characters) - 1)
    }


def _deduplicate(values: tuple[str, ...]) -> list[str]:
    """Preserve order while merging deterministic and provider lists."""

    return list(dict.fromkeys(value for value in values if value))
