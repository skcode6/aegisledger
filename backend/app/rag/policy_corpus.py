POLICY_DOCUMENTS = [
    {
        "policy_id": "POL-FRAUD-01",
        "domain": "fraud",
        "title": "Multi-Account Fraud Ring & Shared Identity Freeze Policy",
        "severity": "critical",
        "content": (
            "Any customer account linked within 2 hops of a confirmed fraudulent account via "
            "shared device fingerprint, IP address, or linked bank account must receive an "
            "immediate freeze_account action. All credit lines, BNPL offers, and instant "
            "transfers must be revoked pending Special Investigations Unit (SIU) review."
        ),
    },
    {
        "policy_id": "POL-FRAUD-02",
        "domain": "fraud",
        "title": "72-Hour Velocity Spike & Rapid Drain Controls",
        "severity": "high",
        "content": (
            "Accounts exhibiting over 70% of lifetime transaction volume within a rolling "
            "72-hour window combined with a high ratio of instant wallet transfers indicate "
            "account takeover or mule-ring cash-out behavior. When fraud probability exceeds "
            "0.75, apply freeze_account; between 0.35 and 0.75, route to manual_review."
        ),
    },
    {
        "policy_id": "POL-CREDIT-01",
        "domain": "credit",
        "title": "Credit Bust-Out & High Utilization Underwriting Guardrail",
        "severity": "high",
        "content": (
            "Borrowers with credit utilization at or above 85%, multiple late payments in the "
            "trailing 12 months, and sudden 72-hour spending bursts exhibit classic credit "
            "bust-out risk. Restrict account to Credit Tier D or E, block unsecured credit "
            "expansion, and trigger manual_review or freeze_account."
        ),
    },
    {
        "policy_id": "POL-CREDIT-02",
        "domain": "credit",
        "title": "Consumer Credit Tiering & Product Eligibility Matrix",
        "severity": "standard",
        "content": (
            "Clean verified accounts with fraud probability below 0.35 qualify by credit tier: "
            "Tier A (760+) and Tier B (700-759) are eligible for the Aegis Cashback Credit "
            "Line ($15k), Pay-in-4 BNPL (0% APR), and Instant Wallet Transfers. Tier C (640-699) "
            "qualifies for standard BNPL and wallet transfers. Tier D (580-639) is limited to "
            "the Secured Credit Builder Card. Tier E (<580) is ineligible for unsecured credit."
        ),
    },
    {
        "policy_id": "POL-MERCH-01",
        "domain": "merchant",
        "title": "Card Network Chargeback Limit & 15% Rolling Reserve Policy",
        "severity": "high",
        "content": (
            "Card networks enforce a strict 1.0% monthly chargeback monitoring threshold. "
            "Merchants reaching or exceeding a 1.5% chargeback rate, or seller risk probability "
            "above 0.50 without fraud-ring links, must be placed on rolling_reserve_15pct with "
            "delayed T+5 settlement and removed from Instant Merchant Payouts."
        ),
    },
    {
        "policy_id": "POL-MERCH-02",
        "domain": "merchant",
        "title": "Shell Merchant & Collusive Laundering Payout Freeze Policy",
        "severity": "critical",
        "content": (
            "Any merchant whose settlement bank account is connected within 2 hops to confirmed "
            "fraud accounts, or whose seller risk probability exceeds 0.80, represents potential "
            "collusive laundering or shell-merchant liquidation. Immediately execute "
            "freeze_payouts and escalate for Suspicious Activity Report (SAR) evaluation."
        ),
    },
    {
        "policy_id": "POL-MERCH-03",
        "domain": "merchant",
        "title": "High-Risk MCC & Extended Fulfillment Underwriting Standard",
        "severity": "medium",
        "content": (
            "Merchants operating in elevated-risk MCC categories such as Digital Gift Cards or "
            "Travel & Ticketing with average order fulfillment exceeding 6 days carry elevated "
            "non-delivery dispute exposure. Require manual_review or a rolling reserve before "
            "enabling Working Capital Lines or Instant Payouts."
        ),
    },
    {
        "policy_id": "POL-KYC-01",
        "domain": "compliance",
        "title": "Unverified KYC & Newly Onboarded Entity Exposure Cap",
        "severity": "medium",
        "content": (
            "Accounts with pending or unverified KYC status, or tenure under 90 days, cannot "
            "be auto-approved for high credit limits or instant payout settlement. Route "
            "elevated-activity new accounts to manual_review for identity verification."
        ),
    },
    {
        "policy_id": "POL-HITL-01",
        "domain": "governance",
        "title": "Human-in-the-Loop (HITL) Escalation & Analyst Sign-Off Policy",
        "severity": "high",
        "content": (
            "Borderline cases where quantitative risk probability falls between 0.35 and 0.75, "
            "or where ML scores conflict with graph or merchant telemetry, must pause in the "
            "HITL Review Queue under manual_review until a human risk analyst records an "
            "approve, override, or freeze disposition with an audit rationale."
        ),
    },
    {
        "policy_id": "POL-COMP-01",
        "domain": "compliance",
        "title": "Explainable Adverse Action & Citation Audit Requirement",
        "severity": "standard",
        "content": (
            "Every automated account freeze, payout hold, rolling reserve, or credit denial "
            "must include explicit policy citations (e.g., [POL-FRAUD-01]), top quantitative "
            "risk drivers, and graph evidence so compliance teams can generate auditable "
            "adverse-action notices."
        ),
    },
]
