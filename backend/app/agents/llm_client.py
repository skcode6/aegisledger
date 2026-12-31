import json
import os
import re
import time
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv()

ALLOWED_ACTIONS = {
    "approve",
    "manual_review",
    "rolling_reserve_15pct",
    "freeze_account",
    "freeze_payouts",
}

GEMINI_OPENAI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
)
GROQ_OPENAI_URL = "https://api.groq.com/openai/v1/chat/completions"


def _build_deterministic_memo(
    score_data: dict[str, Any],
    policies: list[dict[str, Any]],
) -> dict[str, Any]:
    """Zero-cost, policy-grounded synthesis used as fallback or in deterministic tests."""
    entity_type = score_data["entity_type"]
    entity_id = score_data["entity_id"]
    name = score_data["name"]
    action = score_data["recommended_action"]
    prob = float(score_data.get("fraud_prob", score_data.get("seller_risk_prob", 0.0)))
    graph = score_data["graph"]
    drivers = score_data.get("risk_drivers", [])

    policy_ids = [p["policy_id"] for p in policies]
    primary_citations = policy_ids[:3] if policy_ids else ["POL-COMP-01"]
    cite_str = " ".join(f"[{pid}]" for pid in primary_citations)

    driver_bits = (
        "; ".join(f"{d['label']} ({d['value']})" for d in drivers[:3])
        if drivers
        else "all quantitative and behavioral telemetry within clean baseline"
    )

    if action in ("freeze_account", "freeze_payouts"):
        summary = (
            f"High-severity risk detected for {entity_type} {entity_id} ({name}) with "
            f"risk probability {prob * 100:.1f}%. Executing {action} under {cite_str}."
        )
        rationale = (
            f"Quantitative telemetry and 2-hop identity graph analysis flagged elevated exposure: "
            f"{driver_bits}. Identity component contains {graph['linked_confirmed_fraud_2hop']} "
            f"confirmed fraud link(s) within 2 hops (fraud_ring_flag={graph['fraud_ring_flag']}). "
            f"Per {cite_str}, immediate containment and compliance escalation are required."
        )
        next_steps = [
            f"Enforce {action} and block credit/payout channels immediately.",
            "Route case to HITL Review Queue for SIU / SAR compliance sign-off.",
            "Preserve 2-hop identity graph snapshot for adverse-action audit trail.",
        ]
    elif action in ("manual_review", "rolling_reserve_15pct"):
        summary = (
            f"Elevated risk signals for {entity_type} {entity_id} ({name}) "
            f"({prob * 100:.1f}% risk probability). Applying {action} per {cite_str}."
        )
        rationale = (
            f"Primary drivers: {driver_bits}. Risk sits in the escalation band requiring "
            f"human analyst review and risk mitigation controls under {cite_str}."
        )
        next_steps = [
            f"Apply interim control ({action}) and pause auto-approval.",
            "Queue case in HITL Review Queue for analyst verification.",
            "Re-score entity after documentation or reserve verification.",
        ]
    else:
        tier_note = (
            f" (Credit Tier {score_data['credit_tier']}, score {score_data['credit_score']})"
            if score_data.get("credit_tier")
            else ""
        )
        summary = (
            f"Low-risk profile verified for {entity_type} {entity_id} ({name}){tier_note} "
            f"with {prob * 100:.1f}% risk probability. Auto-approved under {cite_str}."
        )
        rationale = (
            f"No 2-hop fraud-ring links detected and {driver_bits}. Account satisfies "
            f"underwriting eligibility criteria in {cite_str}."
        )
        next_steps = [
            "Auto-approve standard platform access and eligible product offers.",
            "Continue passive 72-hour velocity and chargeback monitoring.",
        ]

    return {
        "recommended_action": action,
        "confidence": round(max(prob, 1.0 - prob), 3),
        "executive_summary": summary,
        "detailed_rationale": rationale,
        "citations": primary_citations,
        "next_steps": next_steps,
    }


def _call_openai_compatible(
    url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    with httpx.Client(timeout=18.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    raw_content = data["choices"][0]["message"]["content"]
    # Strip markdown code fences if a model wraps JSON
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_content.strip())
    return json.loads(cleaned)


def synthesize_adjudication(
    score_data: dict[str, Any],
    policies: list[dict[str, Any]],
    provider: str = "auto",
) -> dict[str, Any]:
    """Synthesize a cited risk memo via Gemini, Groq, or deterministic policy fallback."""
    started = time.perf_counter()
    req_provider = provider.lower().strip()

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

    valid_policy_ids = {p["policy_id"] for p in policies}

    system_prompt = (
        "You are the AegisLedger Principal Risk Adjudicator. Given quantitative ML scores, "
        "2-hop identity graph signals, and retrieved fintech policies, return ONLY valid JSON "
        "with keys: recommended_action (one of approve, manual_review, rolling_reserve_15pct, "
        "freeze_account, freeze_payouts), confidence (0.0-1.0 float), executive_summary (2 "
        "sentences max), detailed_rationale (concise paragraph citing retrieved policy IDs like "
        "[POL-FRAUD-01]), citations (array of ONLY policy_id strings present in the retrieved "
        "policies), and next_steps (array of 2-3 concrete operational actions). Never invent "
        "policy IDs or override confirmed 2-hop fraud-ring freezes."
    )
    user_payload = {
        "entity": {
            "id": score_data["entity_id"],
            "type": score_data["entity_type"],
            "name": score_data["name"],
            "quant_recommended_action": score_data["recommended_action"],
            "fraud_prob": score_data.get("fraud_prob"),
            "seller_risk_prob": score_data.get("seller_risk_prob"),
            "credit_score": score_data.get("credit_score"),
            "credit_tier": score_data.get("credit_tier"),
            "risk_drivers": score_data.get("risk_drivers", []),
            "graph_summary": {
                "fraud_ring_flag": score_data["graph"]["fraud_ring_flag"],
                "linked_confirmed_fraud_2hop": score_data["graph"][
                    "linked_confirmed_fraud_2hop"
                ],
                "shared_device_accounts": score_data["graph"]["shared_device_accounts"],
                "shared_bank_accounts": score_data["graph"]["shared_bank_accounts"],
            },
        },
        "retrieved_policies": [
            {
                "policy_id": p["policy_id"],
                "title": p["title"],
                "severity": p["severity"],
                "content": p["content"],
            }
            for p in policies
        ],
    }

    attempts: list[tuple[str, str, str, str]] = []
    if req_provider == "gemini" and gemini_key:
        attempts.append(("live_gemini", GEMINI_OPENAI_URL, gemini_key, gemini_model))
    elif req_provider == "groq" and groq_key:
        attempts.append(("live_groq", GROQ_OPENAI_URL, groq_key, groq_model))
    elif req_provider == "auto":
        if gemini_key:
            attempts.append(
                ("live_gemini", GEMINI_OPENAI_URL, gemini_key, gemini_model)
            )
        if groq_key:
            attempts.append(("live_groq", GROQ_OPENAI_URL, groq_key, groq_model))

    fallback_reason: str | None = None
    for mode_label, url, api_key, model_name in attempts:
        try:
            parsed = _call_openai_compatible(
                url=url,
                api_key=api_key,
                model=model_name,
                system_prompt=system_prompt,
                user_prompt=json.dumps(user_payload),
            )
            action = str(
                parsed.get("recommended_action", score_data["recommended_action"])
            )
            if action not in ALLOWED_ACTIONS:
                action = score_data["recommended_action"]
            # Safety guardrail: never downgrade a confirmed 2-hop fraud ring freeze
            if score_data["graph"]["fraud_ring_flag"]:
                action = score_data["recommended_action"]

            raw_cites = parsed.get("citations", [])
            grounded_cites = [c for c in raw_cites if c in valid_policy_ids]
            if not grounded_cites:
                grounded_cites = [p["policy_id"] for p in policies[:2]]

            memo = {
                "recommended_action": action,
                "confidence": round(float(parsed.get("confidence", 0.9)), 3),
                "executive_summary": str(parsed.get("executive_summary", "")).strip(),
                "detailed_rationale": str(parsed.get("detailed_rationale", "")).strip(),
                "citations": grounded_cites,
                "next_steps": [str(s) for s in parsed.get("next_steps", [])[:4]],
            }
            if memo["executive_summary"] and memo["detailed_rationale"]:
                return {
                    "memo": memo,
                    "provider_used": mode_label,
                    "model_used": model_name,
                    "llm_latency_ms": round(
                        (time.perf_counter() - started) * 1000.0, 2
                    ),
                    "fallback_reason": None,
                }
        except Exception as exc:
            fallback_reason = f"{mode_label} unavailable ({type(exc).__name__})"

    memo = _build_deterministic_memo(score_data, policies)
    return {
        "memo": memo,
        "provider_used": "policy_fallback",
        "model_used": "deterministic-policy-v1",
        "llm_latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "fallback_reason": fallback_reason
        or (
            "deterministic mode requested"
            if req_provider == "deterministic"
            else "no LLM API key configured"
        ),
    }
