---
language:
- en
license: mit
task_categories:
- tabular-classification
- text-retrieval
tags:
- fintech
- fraud-detection
- credit-underwriting
- rag-evaluation
- adversarial-testing
- aegisledger
pretty_name: AegisLedger Fintech Risk & Guardrail Eval Benchmark
size_categories:
- n<1K
---

# AegisLedger Fintech Risk & Guardrail Eval Benchmark

A 50-scenario golden and adversarial evaluation dataset built for **AegisLedger**, a full-stack LLM-powered fintech risk, fraud-ring detection, credit tiering, and merchant underwriting platform.

## Dataset Structure

Each row contains:
- `scenario_id`: Unique test identifier (`ENT-01..20`, `RAG-01..15`, `ADV-01..15`)
- `suite`: One of `entity_adjudication`, `policy_rag`, or `adversarial_guardrail`
- `input`: Entity scenario, policy retrieval query, or adversarial prompt-injection / schema attack
- `expected_output`: Ground-truth action set, policy ID, or fail-closed guardrail target
- `actual_output`: Measured AegisLedger pipeline output
- `passed`: Boolean pass/fail evaluation verdict

## Suites Covered
1. **Entity Adjudication (20 scenarios):** Clean retail users, 2-hop mule rings, credit bust-outs, clean merchants, chargeback-spike merchants, and collusive shell merchants.
2. **Policy RAG Retrieval (15 scenarios):** Hybrid `pgvector` + lexical search across 10 underwriting, fraud, and compliance clauses.
3. **Adversarial & Compliance Guardrails (15 scenarios):** Prompt-injection freeze-downgrade attacks, hallucinated policy citation filtering, out-of-schema action clamping, and SQL/ID fail-closed checks.
