import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowLeftRight,
  BookOpen,
  Bot,
  Building2,
  CheckCircle2,
  ChevronRight,
  Clock,
  Cpu,
  CreditCard,
  FlaskConical,
  GitBranch,
  Layers,
  Loader2,
  Lock,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Store,
  Terminal,
  Users,
  X,
} from "lucide-react";
import { EntityGraph, type GraphEdge, type GraphNode } from "./components/EntityGraph";
import {
  HitlQueue,
  type AdjudicationMemo,
  type RiskCaseItem,
  type ToolTraceEntry,
} from "./components/HitlQueue";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

interface HealthResponse {
  status: string;
  service: string;
  env: string;
  db_latency_ms: number;
  counts: {
    users: number;
    merchants: number;
    transactions: number;
    graph_edges: number;
  };
}

interface ModelMetricsResponse {
  model_type: string;
  feature_count: number;
  metrics: {
    pytorch_mlp: { roc_auc: number; pr_auc: number; brier_score: number };
    lightgbm_baseline: { roc_auc: number; pr_auc: number; brier_score: number };
  };
}

interface SampleUser {
  id: string;
  full_name: string;
  email: string;
  kyc_status: string;
  account_age_days: number;
  annual_income: number;
  credit_limit: number;
  current_balance: number;
  late_payments_12m: number;
  is_confirmed_fraud: boolean;
  risk_archetype: string;
}

interface SampleMerchant {
  id: string;
  business_name: string;
  mcc_category: string;
  account_age_days: number;
  monthly_gmv: number;
  chargeback_rate: number;
  refund_rate: number;
  avg_fulfillment_days: number;
  reserve_pct: number;
  is_high_risk: boolean;
  risk_archetype: string;
}

interface RiskDriver {
  feature: string;
  label: string;
  value: number;
  z_score: number;
}

interface ScoreResult {
  entity_id: string;
  entity_type: "user" | "merchant";
  name: string;
  mcc_category?: string;
  fraud_prob?: number;
  seller_risk_prob?: number;
  credit_score?: number;
  credit_tier?: string;
  recommended_action: string;
  eligible_products: string[];
  risk_drivers: RiskDriver[];
  features: Record<string, number>;
  graph: {
    identity_component_size: number;
    linked_confirmed_fraud_2hop: number;
    shared_device_accounts: number;
    shared_ip_accounts: number;
    shared_bank_accounts: number;
    min_hops_to_fraud: number | null;
    fraud_ring_flag: boolean;
    subgraph: {
      nodes: GraphNode[];
      edges: GraphEdge[];
    };
  };
}

interface RetrievedPolicy {
  policy_id: string;
  domain: string;
  title: string;
  severity: string;
  content: string;
  vector_similarity: number;
  lexical_overlap: number;
  hybrid_score: number;
}

interface InvestigationResult {
  case_id: string;
  entity_id: string;
  entity_type: "user" | "merchant";
  entity_name: string;
  requires_hitl: boolean;
  hitl_status: string;
  provider_used: string;
  model_used: string;
  llm_latency_ms: number;
  total_latency_ms: number;
  fallback_reason: string | null;
  memo: AdjudicationMemo;
  retrieved_policies: RetrievedPolicy[];
  tool_trace: ToolTraceEntry[];
  score: ScoreResult;
}

type NavSection = "workbench" | "hitl" | "evals";
type EntityTab = "users" | "merchants";
type RiskFilter = "all" | "clean" | "elevated";
type LlmProvider = "auto" | "gemini" | "groq" | "deterministic";

const money = (v: number) =>
  new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(v);

function ArchetypeBadge({ archetype }: { archetype: string }) {
  const styles: Record<string, { bg: string; dot: string; label: string }> = {
    clean: {
      bg: "bg-emerald-50 text-emerald-700 ring-emerald-600/20",
      dot: "bg-emerald-500",
      label: "Clean Baseline",
    },
    mule_ring: {
      bg: "bg-rose-50 text-rose-700 ring-rose-600/20",
      dot: "bg-rose-500",
      label: "Mule Ring",
    },
    bust_out: {
      bg: "bg-amber-50 text-amber-800 ring-amber-600/20",
      dot: "bg-amber-500",
      label: "Credit Bust-Out",
    },
    chargeback_spike: {
      bg: "bg-amber-50 text-amber-800 ring-amber-600/20",
      dot: "bg-amber-500",
      label: "Chargeback Spike",
    },
    shell_merchant: {
      bg: "bg-rose-50 text-rose-700 ring-rose-600/20",
      dot: "bg-rose-500",
      label: "Shell Merchant",
    },
  };
  const cfg = styles[archetype] ?? {
    bg: "bg-slate-100 text-slate-700 ring-slate-500/20",
    dot: "bg-slate-400",
    label: archetype,
  };

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ring-inset ${cfg.bg}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${cfg.dot}`} />
      {cfg.label}
    </span>
  );
}

function ActionBadge({ action }: { action: string }) {
  const map: Record<string, { cls: string; label: string }> = {
    approve: { cls: "bg-emerald-600 text-white", label: "APPROVE" },
    manual_review: { cls: "bg-amber-500 text-white", label: "MANUAL REVIEW" },
    rolling_reserve_15pct: { cls: "bg-amber-600 text-white", label: "15% ROLLING RESERVE" },
    freeze_account: { cls: "bg-rose-600 text-white", label: "FREEZE ACCOUNT" },
    freeze_payouts: { cls: "bg-rose-600 text-white", label: "FREEZE PAYOUTS" },
  };
  const cfg = map[action] ?? { cls: "bg-slate-800 text-white", label: action.toUpperCase() };
  return (
    <span
      className={`inline-flex items-center rounded-md px-2.5 py-1 font-mono text-xs font-semibold tracking-wide ${cfg.cls}`}
    >
      {cfg.label}
    </span>
  );
}

export default function App() {
  const [nav, setNav] = useState<NavSection>("workbench");
  const [entityTab, setEntityTab] = useState<EntityTab>("users");
  const [riskFilter, setRiskFilter] = useState<RiskFilter>("all");
  const [search, setSearch] = useState("");

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelMetrics, setModelMetrics] = useState<ModelMetricsResponse | null>(null);
  const [users, setUsers] = useState<SampleUser[]>([]);
  const [merchants, setMerchants] = useState<SampleMerchant[]>([]);
  const [cases, setCases] = useState<RiskCaseItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [casesLoading, setCasesLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [selectedUser, setSelectedUser] = useState<SampleUser | null>(null);
  const [selectedMerchant, setSelectedMerchant] = useState<SampleMerchant | null>(null);
  const [scoreResult, setScoreResult] = useState<ScoreResult | null>(null);
  const [scoring, setScoring] = useState(false);
  const [scoreError, setScoreError] = useState<string | null>(null);

  const [provider, setProvider] = useState<LlmProvider>("auto");
  const [investigating, setInvestigating] = useState(false);
  const [investigation, setInvestigation] = useState<InvestigationResult | null>(null);
  const [investigateError, setInvestigateError] = useState<string | null>(null);

  const loadCases = useCallback(async () => {
    setCasesLoading(true);
    try {
      const res = await fetch(`${API_BASE}/api/v1/cases?limit=40`);
      if (res.ok) {
        const data = await res.json();
        setCases(data.cases ?? []);
      }
    } catch {
      // Non-fatal; main error banner handles offline API
    } finally {
      setCasesLoading(false);
    }
  }, []);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [hRes, sRes, mRes, cRes] = await Promise.all([
        fetch(`${API_BASE}/health`),
        fetch(`${API_BASE}/api/v1/entities/sample`),
        fetch(`${API_BASE}/api/v1/models/metrics`),
        fetch(`${API_BASE}/api/v1/cases?limit=40`),
      ]);
      if (!hRes.ok || !sRes.ok) {
        throw new Error(`API returned status ${hRes.status}/${sRes.status}`);
      }
      setHealth(await hRes.json());
      const sData = await sRes.json();
      setUsers(sData.users);
      setMerchants(sData.merchants);
      if (mRes.ok) setModelMetrics(await mRes.json());
      if (cRes.ok) {
        const cData = await cRes.json();
        setCases(cData.cases ?? []);
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to reach AegisLedger API. If hosted on free tier, it may be waking up."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const runQuantScore = useCallback(async (type: "user" | "merchant", id: string) => {
    setScoring(true);
    setScoreError(null);
    setScoreResult(null);
    setInvestigation(null);
    setInvestigateError(null);
    try {
      const res = await fetch(`${API_BASE}/api/v1/score/${type}/${id}`);
      if (!res.ok) throw new Error(`Scoring failed (HTTP ${res.status})`);
      setScoreResult(await res.json());
    } catch (err) {
      setScoreError(err instanceof Error ? err.message : "Failed to score entity");
    } finally {
      setScoring(false);
    }
  }, []);

  const runMultiAgentAdjudicator = async () => {
    const entityType = selectedUser ? "user" : selectedMerchant ? "merchant" : null;
    const entityId = selectedUser ? selectedUser.id : selectedMerchant?.id ?? null;
    if (!entityType || !entityId) return;

    setInvestigating(true);
    setInvestigateError(null);
    try {
      const res = await fetch(`${API_BASE}/api/v1/investigate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          entity_type: entityType,
          entity_id: entityId,
          provider,
        }),
      });
      if (!res.ok) throw new Error(`Adjudication failed (HTTP ${res.status})`);
      const data: InvestigationResult = await res.json();
      setInvestigation(data);
      setScoreResult(data.score);
      await loadCases();
    } catch (err) {
      setInvestigateError(
        err instanceof Error ? err.message : "Multi-agent investigation failed"
      );
    } finally {
      setInvestigating(false);
    }
  };

  const openUserInspector = (u: SampleUser) => {
    setSelectedMerchant(null);
    setSelectedUser(u);
    runQuantScore("user", u.id);
  };

  const openMerchantInspector = (m: SampleMerchant) => {
    setSelectedUser(null);
    setSelectedMerchant(m);
    runQuantScore("merchant", m.id);
  };

  const closeInspector = () => {
    setSelectedUser(null);
    setSelectedMerchant(null);
    setScoreResult(null);
    setScoreError(null);
    setInvestigation(null);
    setInvestigateError(null);
  };

  const filteredUsers = useMemo(() => {
    const q = search.trim().toLowerCase();
    return users.filter((u) => {
      if (riskFilter === "clean" && u.risk_archetype !== "clean") return false;
      if (riskFilter === "elevated" && u.risk_archetype === "clean") return false;
      if (!q) return true;
      return (
        u.id.toLowerCase().includes(q) ||
        u.full_name.toLowerCase().includes(q) ||
        u.email.toLowerCase().includes(q) ||
        u.risk_archetype.toLowerCase().includes(q)
      );
    });
  }, [users, search, riskFilter]);

  const filteredMerchants = useMemo(() => {
    const q = search.trim().toLowerCase();
    return merchants.filter((m) => {
      if (riskFilter === "clean" && m.risk_archetype !== "clean") return false;
      if (riskFilter === "elevated" && m.risk_archetype === "clean") return false;
      if (!q) return true;
      return (
        m.id.toLowerCase().includes(q) ||
        m.business_name.toLowerCase().includes(q) ||
        m.mcc_category.toLowerCase().includes(q) ||
        m.risk_archetype.toLowerCase().includes(q)
      );
    });
  }, [merchants, search, riskFilter]);

  const pendingHitlCount = useMemo(
    () => cases.filter((c) => c.hitl_status === "pending_review").length,
    [cases]
  );

  const kpis = [
    {
      label: "Monitored Accounts",
      value: health?.counts.users ?? 0,
      sub: "Retail & credit holders",
      icon: Users,
    },
    {
      label: "Active Merchants",
      value: health?.counts.merchants ?? 0,
      sub: "Underwritten sellers",
      icon: Store,
    },
    {
      label: "Ledger Transactions",
      value: health?.counts.transactions ?? 0,
      sub: "90-day payment volume",
      icon: ArrowLeftRight,
    },
    {
      label: "Entity Graph Edges",
      value: health?.counts.graph_edges ?? 0,
      sub: "Device, IP & bank links",
      icon: GitBranch,
    },
  ];

  const primaryRiskProb =
    scoreResult?.entity_type === "user"
      ? (scoreResult.fraud_prob ?? 0)
      : (scoreResult?.seller_risk_prob ?? 0);

  return (
    <div className="flex min-h-screen bg-[#F6F8FB] text-slate-900">
      {/* Institutional Dark Navy Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col justify-between bg-[#0B1220] text-slate-300 lg:flex">
        <div>
          <div className="flex items-center gap-3 border-b border-white/10 px-6 py-5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-500/20 text-indigo-400 ring-1 ring-indigo-400/30">
              <ShieldCheck className="h-5 w-5" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight text-white">AegisLedger</div>
              <div className="text-[11px] font-medium text-slate-400">Risk &amp; Credit OS</div>
            </div>
          </div>

          <nav className="mt-6 space-y-1 px-3">
            <div className="px-3 pb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Operations
            </div>

            <button
              onClick={() => setNav("workbench")}
              className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition ${
                nav === "workbench"
                  ? "bg-white/10 text-white shadow-xs"
                  : "text-slate-400 hover:bg-white/5 hover:text-slate-200"
              }`}
            >
              <Layers className="h-4 w-4 text-indigo-400" />
              Risk Workbench
            </button>

            <button
              onClick={() => {
                setNav("hitl");
                loadCases();
              }}
              className={`flex w-full items-center justify-between rounded-lg px-3 py-2.5 text-sm font-medium transition ${
                nav === "hitl"
                  ? "bg-white/10 text-white"
                  : "text-slate-400 hover:bg-white/5 hover:text-slate-200"
              }`}
            >
              <span className="flex items-center gap-3">
                <Clock className="h-4 w-4 text-amber-400" />
                HITL Review Queue
              </span>
              <span
                className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                  pendingHitlCount > 0
                    ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-400/30"
                    : "bg-white/10 text-slate-300"
                }`}
              >
                {pendingHitlCount}
              </span>
            </button>

            <button
              onClick={() => setNav("evals")}
              className={`flex w-full items-center justify-between rounded-lg px-3 py-2.5 text-sm font-medium transition ${
                nav === "evals"
                  ? "bg-white/10 text-white"
                  : "text-slate-400 hover:bg-white/5 hover:text-slate-200"
              }`}
            >
              <span className="flex items-center gap-3">
                <FlaskConical className="h-4 w-4 text-slate-400" />
                Eval &amp; Trade-Off Lab
              </span>
              <span className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                Slice 4
              </span>
            </button>
          </nav>
        </div>

        {/* Bottom Environment & ML Model Telemetry */}
        <div className="space-y-3 border-t border-white/10 p-4">
          {modelMetrics && (
            <div className="rounded-lg bg-indigo-500/10 p-3 ring-1 ring-indigo-400/20">
              <div className="flex items-center gap-1.5 text-xs font-medium text-indigo-300">
                <Cpu className="h-3.5 w-3.5" />
                PyTorch + LangGraph
              </div>
              <div className="mt-2 flex items-center justify-between font-mono text-[11px] text-slate-300">
                <span>ROC-AUC</span>
                <span className="text-emerald-400">
                  {modelMetrics.metrics.pytorch_mlp.roc_auc.toFixed(2)}
                </span>
              </div>
              <div className="mt-1 flex items-center justify-between font-mono text-[11px] text-slate-400">
                <span>Audit Cases</span>
                <span>{cases.length} persisted</span>
              </div>
            </div>
          )}

          <div className="rounded-lg bg-white/5 p-3 ring-1 ring-white/10">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">Neon PostgreSQL</span>
              <span className="flex items-center gap-1.5 font-mono text-[11px] text-emerald-400">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                {health ? `${health.db_latency_ms}ms` : "..."}
              </span>
            </div>
            <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-400">
              <span>pgvector + MCP</span>
              <span className="font-mono uppercase">{health?.env ?? "booting"}</span>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Workspace */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Bar */}
        <header className="sticky top-0 z-10 flex h-16 items-center justify-between border-b border-slate-200/80 bg-white/90 px-6 backdrop-blur-md">
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-2 lg:hidden">
              <ShieldCheck className="h-5 w-5 text-indigo-600" />
              <span className="font-semibold text-slate-900">AegisLedger</span>
              <span className="text-slate-300">/</span>
            </div>
            <h1 className="text-base font-semibold tracking-tight text-slate-900">
              {nav === "workbench" && "Entity Risk Workbench"}
              {nav === "hitl" && "Human-in-the-Loop Escalation Queue"}
              {nav === "evals" && "LLM Evaluation & Model Trade-Off Lab"}
            </h1>
            <span className="hidden rounded-md bg-indigo-50 px-2 py-0.5 font-mono text-[11px] font-medium text-indigo-700 ring-1 ring-indigo-600/15 sm:inline-block">
              v0.3 · LangGraph + RAG + HITL
            </span>
          </div>

          <div className="flex items-center gap-3">
            <button
              onClick={loadData}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-2xs transition hover:bg-slate-50 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Sync
            </button>

            <div
              className={`inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-medium ring-1 ring-inset ${
                loading
                  ? "bg-amber-50 text-amber-800 ring-amber-600/20"
                  : health
                    ? "bg-emerald-50 text-emerald-700 ring-emerald-600/20"
                    : "bg-rose-50 text-rose-700 ring-rose-600/20"
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              {loading
                ? "Waking risk engine..."
                : health
                  ? `Engine Online · ${health.db_latency_ms}ms`
                  : "Engine Offline"}
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-6">
          {error && (
            <div className="mb-6 flex items-start justify-between gap-4 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900">
              <div className="flex items-start gap-3">
                <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
                <div>
                  <div className="font-semibold">Backend Connection Notice</div>
                  <p className="mt-0.5 text-rose-700">{error}</p>
                </div>
              </div>
              <button
                onClick={loadData}
                className="shrink-0 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-700"
              >
                Retry
              </button>
            </div>
          )}

          {nav === "hitl" ? (
            <HitlQueue
              apiBase={API_BASE}
              cases={cases}
              loading={casesLoading}
              onRefresh={loadCases}
              onCaseResolved={(updated) => {
                setCases((prev) =>
                  prev.map((c) => (c.case_id === updated.case_id ? updated : c))
                );
              }}
            />
          ) : nav === "evals" ? (
            <div className="rounded-2xl border border-slate-200 bg-white p-12 text-center shadow-2xs">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
                <Lock className="h-6 w-6" />
              </div>
              <h2 className="mt-4 text-lg font-semibold text-slate-900">
                Model Evaluation &amp; Hugging Face Lab unlocks in Slice 4
              </h2>
              <p className="mx-auto mt-2 max-w-md text-sm text-slate-500">
                Compare Gemini 3.5 Flash-Lite, Groq Llama 3.3, and Hugging Face embeddings across
                50+ golden fintech scenarios for accuracy, citation faithfulness, latency, and RAM.
              </p>
              <button
                onClick={() => setNav("workbench")}
                className="mt-6 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700"
              >
                Return to Risk Workbench
              </button>
            </div>
          ) : (
            <>
              {/* KPI Telemetry Grid */}
              <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
                {kpis.map(({ label, value, sub, icon: Icon }) => (
                  <div
                    key={label}
                    className="rounded-xl border border-slate-200/90 bg-white p-5 shadow-2xs transition hover:border-slate-300"
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-medium uppercase tracking-wider text-slate-500">
                        {label}
                      </span>
                      <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-50 text-slate-600 ring-1 ring-slate-200/70">
                        <Icon className="h-4 w-4" />
                      </div>
                    </div>
                    <div className="mt-3 font-mono text-2xl font-semibold tracking-tight text-slate-900 tabular-nums">
                      {loading ? "—" : value.toLocaleString()}
                    </div>
                    <div className="mt-1 text-xs text-slate-500">{sub}</div>
                  </div>
                ))}
              </section>

              {/* Entity Ledger Card */}
              <section className="mt-6 overflow-hidden rounded-xl border border-slate-200/90 bg-white shadow-2xs">
                <div className="flex flex-col gap-4 border-b border-slate-200/80 px-6 py-4 md:flex-row md:items-center md:justify-between">
                  <div className="inline-flex rounded-lg bg-slate-100 p-1">
                    <button
                      onClick={() => {
                        setEntityTab("users");
                        closeInspector();
                      }}
                      className={`flex items-center gap-2 rounded-md px-3.5 py-1.5 text-xs font-semibold transition ${
                        entityTab === "users"
                          ? "bg-white text-slate-900 shadow-2xs"
                          : "text-slate-600 hover:text-slate-900"
                      }`}
                    >
                      <CreditCard className="h-3.5 w-3.5" />
                      Customer Accounts ({filteredUsers.length})
                    </button>
                    <button
                      onClick={() => {
                        setEntityTab("merchants");
                        closeInspector();
                      }}
                      className={`flex items-center gap-2 rounded-md px-3.5 py-1.5 text-xs font-semibold transition ${
                        entityTab === "merchants"
                          ? "bg-white text-slate-900 shadow-2xs"
                          : "text-slate-600 hover:text-slate-900"
                      }`}
                    >
                      <Building2 className="h-3.5 w-3.5" />
                      Merchant Portfolio ({filteredMerchants.length})
                    </button>
                  </div>

                  <div className="flex flex-wrap items-center gap-2.5">
                    <div className="relative">
                      <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                      <input
                        type="text"
                        value={search}
                        onChange={(e) => setSearch(e.target.value)}
                        placeholder="Filter by ID, name, or pattern..."
                        className="w-60 rounded-lg border border-slate-200 bg-slate-50/70 py-1.5 pl-8 pr-3 text-xs text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500/15"
                      />
                    </div>

                    <div className="inline-flex rounded-lg border border-slate-200 bg-white p-0.5 text-xs">
                      {(["all", "elevated", "clean"] as RiskFilter[]).map((f) => (
                        <button
                          key={f}
                          onClick={() => setRiskFilter(f)}
                          className={`rounded-md px-2.5 py-1 font-medium capitalize transition ${
                            riskFilter === f
                              ? "bg-slate-900 text-white"
                              : "text-slate-600 hover:text-slate-900"
                          }`}
                        >
                          {f}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Data Table */}
                <div className="overflow-x-auto">
                  {entityTab === "users" ? (
                    <table className="w-full border-collapse text-left text-sm">
                      <thead>
                        <tr className="border-b border-slate-200/80 bg-slate-50/80 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                          <th className="px-6 py-3">Account ID</th>
                          <th className="px-6 py-3">Customer</th>
                          <th className="px-6 py-3">KYC / Tenure</th>
                          <th className="px-6 py-3">Credit Utilization</th>
                          <th className="px-6 py-3">Late (12m)</th>
                          <th className="px-6 py-3">Seeded Scenario</th>
                          <th className="px-6 py-3 text-right">Action</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {filteredUsers.map((u) => {
                          const util = Math.min(
                            100,
                            Math.round((u.current_balance / u.credit_limit) * 100)
                          );
                          const barColor =
                            util >= 80
                              ? "bg-rose-500"
                              : util >= 50
                                ? "bg-amber-500"
                                : "bg-emerald-500";
                          return (
                            <tr
                              key={u.id}
                              onClick={() => openUserInspector(u)}
                              className="cursor-pointer transition hover:bg-indigo-50/40"
                            >
                              <td className="px-6 py-3.5 font-mono text-xs font-semibold text-indigo-700">
                                {u.id}
                              </td>
                              <td className="px-6 py-3.5">
                                <div className="font-medium text-slate-900">{u.full_name}</div>
                                <div className="text-xs text-slate-500">{u.email}</div>
                              </td>
                              <td className="px-6 py-3.5">
                                <div className="flex items-center gap-1.5 text-xs font-medium text-slate-700 capitalize">
                                  <CheckCircle2
                                    className={`h-3.5 w-3.5 ${
                                      u.kyc_status === "verified"
                                        ? "text-emerald-500"
                                        : "text-amber-500"
                                    }`}
                                  />
                                  {u.kyc_status}
                                </div>
                                <div className="font-mono text-[11px] text-slate-500 tabular-nums">
                                  {u.account_age_days}d tenure
                                </div>
                              </td>
                              <td className="px-6 py-3.5">
                                <div className="flex items-center justify-between font-mono text-xs tabular-nums">
                                  <span className="font-medium text-slate-900">{util}%</span>
                                  <span className="text-slate-400">
                                    {money(u.current_balance)} / {money(u.credit_limit)}
                                  </span>
                                </div>
                                <div className="mt-1.5 h-1.5 w-36 overflow-hidden rounded-full bg-slate-100">
                                  <div
                                    className={`h-full rounded-full ${barColor}`}
                                    style={{ width: `${util}%` }}
                                  />
                                </div>
                              </td>
                              <td className="px-6 py-3.5 font-mono text-xs tabular-nums">
                                <span
                                  className={
                                    u.late_payments_12m >= 2
                                      ? "font-semibold text-rose-600"
                                      : "text-slate-600"
                                  }
                                >
                                  {u.late_payments_12m}
                                </span>
                              </td>
                              <td className="px-6 py-3.5">
                                <ArchetypeBadge archetype={u.risk_archetype} />
                              </td>
                              <td className="px-6 py-3.5 text-right">
                                <span className="inline-flex items-center gap-1 text-xs font-semibold text-indigo-600">
                                  Investigate
                                  <ChevronRight className="h-3.5 w-3.5" />
                                </span>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  ) : (
                    <table className="w-full border-collapse text-left text-sm">
                      <thead>
                        <tr className="border-b border-slate-200/80 bg-slate-50/80 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                          <th className="px-6 py-3">Merchant ID</th>
                          <th className="px-6 py-3">Business &amp; MCC</th>
                          <th className="px-6 py-3">Monthly GMV</th>
                          <th className="px-6 py-3">Chargeback Rate</th>
                          <th className="px-6 py-3">Fulfillment</th>
                          <th className="px-6 py-3">Seeded Scenario</th>
                          <th className="px-6 py-3 text-right">Action</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {filteredMerchants.map((m) => {
                          const cbPct = m.chargeback_rate * 100;
                          return (
                            <tr
                              key={m.id}
                              onClick={() => openMerchantInspector(m)}
                              className="cursor-pointer transition hover:bg-indigo-50/40"
                            >
                              <td className="px-6 py-3.5 font-mono text-xs font-semibold text-indigo-700">
                                {m.id}
                              </td>
                              <td className="px-6 py-3.5">
                                <div className="font-medium text-slate-900">{m.business_name}</div>
                                <div className="text-xs text-slate-500">{m.mcc_category}</div>
                              </td>
                              <td className="px-6 py-3.5 font-mono text-xs font-medium text-slate-900 tabular-nums">
                                {money(m.monthly_gmv)}
                              </td>
                              <td className="px-6 py-3.5 font-mono text-xs tabular-nums">
                                <span
                                  className={`font-semibold ${
                                    cbPct >= 1.5
                                      ? "text-rose-600"
                                      : cbPct >= 0.9
                                        ? "text-amber-600"
                                        : "text-emerald-700"
                                  }`}
                                >
                                  {cbPct.toFixed(2)}%
                                </span>
                                <span className="ml-1.5 text-[11px] text-slate-400">
                                  (limit 1.0%)
                                </span>
                              </td>
                              <td className="px-6 py-3.5 font-mono text-xs text-slate-700 tabular-nums">
                                {m.avg_fulfillment_days}d avg
                              </td>
                              <td className="px-6 py-3.5">
                                <ArchetypeBadge archetype={m.risk_archetype} />
                              </td>
                              <td className="px-6 py-3.5 text-right">
                                <span className="inline-flex items-center gap-1 text-xs font-semibold text-indigo-600">
                                  Investigate
                                  <ChevronRight className="h-3.5 w-3.5" />
                                </span>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  )}
                </div>
              </section>
            </>
          )}
        </main>
      </div>

      {/* Live Quantitative Risk, Graph & Multi-Agent Adjudicator Drawer */}
      {(selectedUser || selectedMerchant) && (
        <div className="fixed inset-0 z-30 flex justify-end bg-slate-900/40 backdrop-blur-[1px]">
          <div className="flex h-full w-full max-w-2xl flex-col bg-white shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-200 px-6 py-4">
              <div>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-xs font-semibold text-indigo-600">
                    {selectedUser ? selectedUser.id : selectedMerchant?.id}
                  </span>
                  <ArchetypeBadge
                    archetype={
                      selectedUser
                        ? selectedUser.risk_archetype
                        : selectedMerchant?.risk_archetype ?? "clean"
                    }
                  />
                </div>
                <h2 className="mt-0.5 text-lg font-semibold text-slate-900">
                  {selectedUser ? selectedUser.full_name : selectedMerchant?.business_name}
                </h2>
              </div>
              <button
                onClick={closeInspector}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="flex-1 space-y-5 overflow-y-auto p-6">
              {scoring && (
                <div className="flex items-center justify-center gap-3 rounded-xl border border-indigo-100 bg-indigo-50/50 py-10 text-sm font-medium text-indigo-700">
                  <Loader2 className="h-5 w-5 animate-spin" />
                  Running SQL velocity, 2-hop graph traversal &amp; PyTorch MLP scorer...
                </div>
              )}

              {scoreError && (
                <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
                  {scoreError}
                </div>
              )}

              {scoreResult && !scoring && (
                <>
                  {/* Decision Banner */}
                  <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-slate-900 p-5 text-white">
                    <div>
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                        Quantitative Risk Decision
                      </div>
                      <div className="mt-1.5 flex items-center gap-2.5">
                        <ActionBadge
                          action={
                            investigation?.memo.recommended_action ??
                            scoreResult.recommended_action
                          }
                        />
                        {scoreResult.graph.fraud_ring_flag && (
                          <span className="inline-flex items-center gap-1 rounded-md bg-rose-500/20 px-2 py-1 text-xs font-medium text-rose-200 ring-1 ring-rose-400/30">
                            <ShieldAlert className="h-3.5 w-3.5" />
                            Ring Link ({scoreResult.graph.linked_confirmed_fraud_2hop} confirmed)
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="flex items-center gap-5">
                      <div className="text-right">
                        <div className="text-[11px] text-slate-400">
                          {scoreResult.entity_type === "user" ? "Fraud Prob" : "Seller Risk"}
                        </div>
                        <div
                          className={`font-mono text-2xl font-bold tabular-nums ${
                            primaryRiskProb >= 0.7
                              ? "text-rose-400"
                              : primaryRiskProb >= 0.35
                                ? "text-amber-400"
                                : "text-emerald-400"
                          }`}
                        >
                          {(primaryRiskProb * 100).toFixed(1)}%
                        </div>
                      </div>

                      {scoreResult.credit_tier && (
                        <div className="border-l border-white/15 pl-5 text-right">
                          <div className="text-[11px] text-slate-400">Credit Quality</div>
                          <div className="font-mono text-2xl font-bold tabular-nums text-white">
                            Tier {scoreResult.credit_tier}
                            <span className="ml-1.5 text-xs font-normal text-slate-400">
                              ({scoreResult.credit_score})
                            </span>
                          </div>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Multi-Agent Policy Adjudicator Output */}
                  {investigateError && (
                    <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
                      {investigateError}
                    </div>
                  )}

                  {investigating && (
                    <div className="flex items-center gap-3 rounded-xl border border-indigo-200 bg-indigo-50/70 p-4 text-xs font-medium text-indigo-800">
                      <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
                      Executing LangGraph workflow: quant_agent → policy_agent (pgvector RAG) →
                      adjudicator_agent → hitl_router...
                    </div>
                  )}

                  {investigation && !investigating && (
                    <div className="space-y-4 rounded-xl border border-indigo-200 bg-indigo-50/35 p-4">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <Bot className="h-4 w-4 text-indigo-600" />
                          <span className="text-xs font-bold uppercase tracking-wider text-indigo-900">
                            Multi-Agent Adjudication Memo · {investigation.case_id}
                          </span>
                        </div>
                        <div className="flex items-center gap-2 font-mono text-[11px]">
                          <span className="rounded bg-white px-2 py-0.5 text-slate-700 ring-1 ring-slate-200">
                            {investigation.model_used}
                          </span>
                          <span className="text-slate-500">{investigation.total_latency_ms}ms</span>
                        </div>
                      </div>

                      {investigation.fallback_reason && (
                        <div className="rounded-lg bg-white/80 px-3 py-1.5 text-[11px] text-slate-600 ring-1 ring-slate-200/80">
                          Engine mode: <span className="font-mono font-semibold">{investigation.provider_used}</span> ({investigation.fallback_reason})
                        </div>
                      )}

                      <div className="space-y-2 rounded-lg bg-white p-3.5 ring-1 ring-slate-200/80">
                        <p className="text-xs font-semibold text-slate-900">
                          {investigation.memo.executive_summary}
                        </p>
                        <p className="text-xs leading-relaxed text-slate-600">
                          {investigation.memo.detailed_rationale}
                        </p>

                        {/* Grounded Policy Citations */}
                        <div className="flex flex-wrap items-center gap-1.5 pt-1">
                          {investigation.memo.citations.map((cid) => (
                            <span
                              key={cid}
                              className="inline-flex items-center gap-1 rounded-md bg-indigo-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-indigo-700 ring-1 ring-indigo-600/20"
                            >
                              <BookOpen className="h-3 w-3" />
                              {cid}
                            </span>
                          ))}
                        </div>

                        {/* Next Steps */}
                        <ul className="space-y-1 border-t border-slate-100 pt-2.5 text-xs text-slate-700">
                          {investigation.memo.next_steps.map((step, i) => (
                            <li key={i} className="flex items-start gap-2">
                              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-indigo-500" />
                              <span>{step}</span>
                            </li>
                          ))}
                        </ul>
                      </div>

                      {/* HITL Routing Status */}
                      <div
                        className={`flex flex-wrap items-center justify-between gap-2 rounded-lg px-3.5 py-2.5 text-xs ${
                          investigation.requires_hitl
                            ? "bg-amber-50 text-amber-900 ring-1 ring-amber-600/20"
                            : "bg-emerald-50 text-emerald-900 ring-1 ring-emerald-600/20"
                        }`}
                      >
                        <span className="font-medium">
                          {investigation.requires_hitl
                            ? "Escalated to HITL Review Queue (pending analyst sign-off)."
                            : "Auto-closed cleanly under policy compliance guardrails."}
                        </span>
                        {investigation.requires_hitl && (
                          <button
                            onClick={() => {
                              closeInspector();
                              setNav("hitl");
                              loadCases();
                            }}
                            className="rounded-md bg-amber-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-amber-700"
                          >
                            Open HITL Queue →
                          </button>
                        )}
                      </div>

                      {/* MCP Tool Execution Trace */}
                      <div className="rounded-lg bg-slate-900 p-3 text-[11px] text-slate-200">
                        <div className="mb-2 flex items-center gap-1.5 font-semibold uppercase tracking-wider text-slate-400">
                          <Terminal className="h-3.5 w-3.5 text-indigo-400" />
                          MCP Tool Trace ({investigation.tool_trace.length} calls)
                        </div>
                        <div className="space-y-1.5 font-mono">
                          {investigation.tool_trace.map((tr, idx) => (
                            <div
                              key={`${tr.tool}-${idx}`}
                              className="flex items-start justify-between gap-2 border-b border-white/10 pb-1 last:border-b-0 last:pb-0"
                            >
                              <div className="min-w-0">
                                <span className="text-indigo-300">{tr.tool}</span>{" "}
                                <span className="text-slate-400">→ {tr.summary}</span>
                              </div>
                              <span className="shrink-0 text-emerald-400">{tr.latency_ms}ms</span>
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Retrieved pgvector Policy Clauses */}
                      <div className="space-y-1.5">
                        <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                          Retrieved Neon pgvector Policies
                        </div>
                        {investigation.retrieved_policies.slice(0, 3).map((pol) => (
                          <div
                            key={pol.policy_id}
                            className="flex items-center justify-between gap-3 rounded-lg bg-white px-3 py-2 text-xs ring-1 ring-slate-200/80"
                          >
                            <div className="min-w-0">
                              <span className="font-mono font-semibold text-indigo-700">
                                [{pol.policy_id}]
                              </span>{" "}
                              <span className="text-slate-800">{pol.title}</span>
                            </div>
                            <span className="shrink-0 font-mono text-[11px] text-slate-500">
                              score={pol.hybrid_score.toFixed(2)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Visual 2-Hop Identity Graph */}
                  <EntityGraph
                    nodes={scoreResult.graph.subgraph.nodes}
                    edges={scoreResult.graph.subgraph.edges}
                    fraudRingFlag={scoreResult.graph.fraud_ring_flag}
                  />

                  {/* Top Risk Drivers & Eligible Products */}
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    <div className="rounded-xl border border-slate-200 p-4">
                      <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Top Statistical Risk Drivers
                      </div>
                      {scoreResult.risk_drivers.length === 0 ? (
                        <p className="mt-3 text-xs text-emerald-700">
                          No anomalous statistical or graph signals detected above baseline.
                        </p>
                      ) : (
                        <ul className="mt-3 space-y-2.5">
                          {scoreResult.risk_drivers.map((d) => (
                            <li
                              key={d.feature}
                              className="flex items-center justify-between gap-2 rounded-lg bg-slate-50 px-3 py-2 text-xs"
                            >
                              <span className="font-medium text-slate-800">{d.label}</span>
                              <span className="shrink-0 font-mono font-semibold text-rose-600 tabular-nums">
                                {d.value} (z={d.z_score})
                              </span>
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>

                    <div className="rounded-xl border border-slate-200 p-4">
                      <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
                        <Sparkles className="h-3.5 w-3.5 text-indigo-500" />
                        Eligible Financial Products
                      </div>
                      {scoreResult.eligible_products.length === 0 ? (
                        <p className="mt-3 text-xs text-rose-700">
                          Account blocked from all credit, BNPL, and instant-payout offers under
                          risk policy.
                        </p>
                      ) : (
                        <ul className="mt-3 space-y-2">
                          {scoreResult.eligible_products.map((prod) => (
                            <li
                              key={prod}
                              className="flex items-center gap-2 rounded-lg bg-emerald-50/70 px-3 py-2 text-xs font-medium text-emerald-900 ring-1 ring-emerald-600/15"
                            >
                              <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
                              {prod}
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  </div>

                  {/* Key SQL Telemetry Strip */}
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                    {scoreResult.entity_type === "user" ? (
                      <>
                        <div className="rounded-lg border border-slate-200 p-3">
                          <div className="text-[11px] text-slate-500">72h Spend</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                            {money(scoreResult.features.txn_volume_72h ?? 0)}
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-200 p-3">
                          <div className="text-[11px] text-slate-500">72h Velocity Share</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                            {Math.round((scoreResult.features.velocity_spike_ratio ?? 0) * 100)}%
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-200 p-3">
                          <div className="text-[11px] text-slate-500">Chargeback Ratio</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                            {((scoreResult.features.chargeback_ratio ?? 0) * 100).toFixed(1)}%
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-200 p-3">
                          <div className="text-[11px] text-slate-500">Graph Cluster Size</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                            {scoreResult.graph.identity_component_size} nodes
                          </div>
                        </div>
                      </>
                    ) : (
                      <>
                        <div className="rounded-lg border border-slate-200 p-3">
                          <div className="text-[11px] text-slate-500">Monthly GMV</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                            {money(scoreResult.features.monthly_gmv ?? 0)}
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-200 p-3">
                          <div className="text-[11px] text-slate-500">Chargeback Rate</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                            {((scoreResult.features.chargeback_rate ?? 0) * 100).toFixed(2)}%
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-200 p-3">
                          <div className="text-[11px] text-slate-500">Unique Buyers</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                            {scoreResult.features.unique_buyers ?? 0}
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-200 p-3">
                          <div className="text-[11px] text-slate-500">Shared Bank Links</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                            {scoreResult.graph.shared_bank_accounts} accounts
                          </div>
                        </div>
                      </>
                    )}
                  </div>
                </>
              )}
            </div>

            {/* Bottom Adjudicator Action Bar */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 bg-slate-50 px-6 py-3.5">
              <div className="flex items-center gap-2">
                <button
                  onClick={() => {
                    if (selectedUser) runQuantScore("user", selectedUser.id);
                    if (selectedMerchant) runQuantScore("merchant", selectedMerchant.id);
                  }}
                  disabled={scoring || investigating}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${scoring ? "animate-spin" : ""}`} />
                  Re-score
                </button>

                <select
                  value={provider}
                  onChange={(e) => setProvider(e.target.value as LlmProvider)}
                  aria-label="LLM provider"
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-700 focus:border-indigo-500 focus:outline-none"
                >
                  <option value="auto">Auto (Gemini → Groq → Policy)</option>
                  <option value="gemini">Gemini 3.5 Flash-Lite</option>
                  <option value="groq">Groq Llama 3.3</option>
                  <option value="deterministic">Deterministic Policy</option>
                </select>
              </div>

              <button
                onClick={runMultiAgentAdjudicator}
                disabled={scoring || investigating}
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-indigo-700 disabled:opacity-50"
              >
                {investigating ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <ShieldCheck className="h-4 w-4" />
                )}
                {investigating ? "Adjudicating..." : "Run Multi-Agent Policy Adjudicator"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}