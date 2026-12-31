---
language:
- en
license: mit
library_name: safetensors
tags:
- fintech
- fraud-detection
- credit-risk
- pytorch
- tabular-mlp
- aegisledger
metrics:
- roc_auc
- average_precision
- brier_score
---

# AegisLedger FraudMLP (`aegisledger_fraud_mlp.safetensors`)

Lightweight PyTorch Tabular MLP trained on SQL transaction velocity features, credit ratios, and 2-hop NetworkX identity-graph features for **AegisLedger** (fintech risk, fraud-ring detection, and credit underwriting platform).

## Architecture
- **Input:** 21 standardized SQL + 2-hop identity graph features
- **Layers:** `Linear(21, 32) -> ReLU -> Dropout(0.2) -> Linear(32, 16) -> ReLU -> Linear(16, 1)`
- **Export Format:** Hugging Face `safetensors` (`float32`), parity verified to `< 1e-6`

## Evaluation Metrics (Holdout Split)

| Model | ROC-AUC | PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: |
| **PyTorch FraudMLP (`safetensors`)** | 1.0 | 1.0 | 0.0 |
| **LightGBM Baseline** | 1.0 | 1.0 | 0.0 |

## Feature Schema
`account_age_days, kyc_verified, annual_income, credit_limit, credit_utilization, debt_to_income, late_payments_12m, txn_count_total, txn_volume_total, avg_txn_amount, max_txn_amount, txn_count_72h, txn_volume_72h, velocity_spike_ratio, chargeback_ratio, instant_transfer_ratio, identity_component_size, linked_confirmed_fraud_2hop, shared_device_accounts, shared_ip_accounts, shared_bank_accounts`
