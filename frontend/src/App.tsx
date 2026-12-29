import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowLeftRight,
  Building2,
  CheckCircle2,
  ChevronRight,
  Clock,
  CreditCard,
  FlaskConical,
  GitBranch,
  Layers,
  Lock,
  RefreshCw,
  Search,
  ShieldCheck,
  Store,
  Users,
  X,
} from "lucide-react";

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

type NavSection = "workbench" | "hitl" | "evals";
type EntityTab = "users" | "merchants";
type RiskFilter = "all" | "clean" | "elevated";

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

export default function App() {
  const [nav, setNav] = useState<NavSection>("workbench");
  const [entityTab, setEntityTab] = useState<EntityTab>("users");
  const [riskFilter, setRiskFilter] = useState<RiskFilter>("all");
  const [search, setSearch] = useState("");

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [users, setUsers] = useState<SampleUser[]>([]);
  const [merchants, setMerchants] = useState<SampleMerchant[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedUser, setSelectedUser] = useState<SampleUser | null>(null);
  const [selectedMerchant, setSelectedMerchant] = useState<SampleMerchant | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [hRes, sRes] = await Promise.all([
        fetch(`${API_BASE}/health`),
        fetch(`${API_BASE}/api/v1/entities/sample`),
      ]);
      if (!hRes.ok || !sRes.ok) {
        throw new Error(`API returned status ${hRes.status}/${sRes.status}`);
      }
      const hData: HealthResponse = await hRes.json();
      const sData = await sRes.json();
      setHealth(hData);
      setUsers(sData.users);
      setMerchants(sData.merchants);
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
              onClick={() => setNav("hitl")}
              className={`flex w-full items-center justify-between rounded-lg px-3 py-2.5 text-sm font-medium transition ${
                nav === "hitl"
                  ? "bg-white/10 text-white"
                  : "text-slate-400 hover:bg-white/5 hover:text-slate-200"
              }`}
            >
              <span className="flex items-center gap-3">
                <Clock className="h-4 w-4 text-slate-400" />
                HITL Review Queue
              </span>
              <span className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                Slice 3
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

        {/* Bottom Environment Telemetry */}
        <div className="border-t border-white/10 p-4">
          <div className="rounded-lg bg-white/5 p-3 ring-1 ring-white/10">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">Neon PostgreSQL</span>
              <span className="flex items-center gap-1.5 font-mono text-[11px] text-emerald-400">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                {health ? `${health.db_latency_ms}ms` : "..."}
              </span>
            </div>
            <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-400">
              <span>pgvector + Graph</span>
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
            <span className="hidden rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[11px] font-medium text-slate-600 sm:inline-block">
              v0.1 · Slice 1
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

          {nav !== "workbench" ? (
            <div className="rounded-2xl border border-slate-200 bg-white p-12 text-center shadow-2xs">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
                <Lock className="h-6 w-6" />
              </div>
              <h2 className="mt-4 text-lg font-semibold text-slate-900">
                {nav === "hitl"
                  ? "HITL Escalation Queue unlocks in Slice 3"
                  : "Model Evaluation Benchmark Lab unlocks in Slice 4"}
              </h2>
              <p className="mx-auto mt-2 max-w-md text-sm text-slate-500">
                {nav === "hitl"
                  ? "Once our LangGraph multi-agent adjudicator is wired up, borderline risk cases will pause here for analyst sign-off and audit logging."
                  : "Compare Gemini Flash, Flash-Lite, and Groq open-weight models across 50+ golden fintech scenarios for accuracy, citation faithfulness, latency, and cost."}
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
                {/* Toolbar */}
                <div className="flex flex-col gap-4 border-b border-slate-200/80 px-6 py-4 md:flex-row md:items-center md:justify-between">
                  <div className="inline-flex rounded-lg bg-slate-100 p-1">
                    <button
                      onClick={() => {
                        setEntityTab("users");
                        setSelectedMerchant(null);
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
                        setSelectedUser(null);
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
                          <th className="px-6 py-3">Ground Truth Scenario</th>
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
                              onClick={() => setSelectedUser(u)}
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
                                  Inspect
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
                          <th className="px-6 py-3">Ground Truth Scenario</th>
                          <th className="px-6 py-3 text-right">Action</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {filteredMerchants.map((m) => {
                          const cbPct = m.chargeback_rate * 100;
                          return (
                            <tr
                              key={m.id}
                              onClick={() => setSelectedMerchant(m)}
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
                                  Inspect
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

      {/* Slide-Over Entity Profile Inspector */}
      {(selectedUser || selectedMerchant) && (
        <div className="fixed inset-0 z-30 flex justify-end bg-slate-900/35 backdrop-blur-[1px]">
          <div className="flex h-full w-full max-w-md flex-col bg-white shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-200 px-6 py-4">
              <div>
                <div className="font-mono text-xs font-semibold text-indigo-600">
                  {selectedUser ? selectedUser.id : selectedMerchant?.id}
                </div>
                <h2 className="text-base font-semibold text-slate-900">
                  {selectedUser ? selectedUser.full_name : selectedMerchant?.business_name}
                </h2>
              </div>
              <button
                onClick={() => {
                  setSelectedUser(null);
                  setSelectedMerchant(null);
                }}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="flex-1 space-y-5 overflow-y-auto p-6">
              <div className="flex items-center justify-between rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                <span className="text-xs font-medium text-slate-600">Seeded Scenario</span>
                <ArchetypeBadge
                  archetype={
                    selectedUser
                      ? selectedUser.risk_archetype
                      : selectedMerchant?.risk_archetype ?? "clean"
                  }
                />
              </div>

              {selectedUser && (
                <dl className="grid grid-cols-2 gap-3 text-sm">
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Annual Income</dt>
                    <dd className="mt-1 font-mono font-semibold text-slate-900 tabular-nums">
                      {money(selectedUser.annual_income)}
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Credit Limit</dt>
                    <dd className="mt-1 font-mono font-semibold text-slate-900 tabular-nums">
                      {money(selectedUser.credit_limit)}
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Current Balance</dt>
                    <dd className="mt-1 font-mono font-semibold text-slate-900 tabular-nums">
                      {money(selectedUser.current_balance)}
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Confirmed Fraud Flag</dt>
                    <dd className="mt-1 font-mono font-semibold text-slate-900">
                      {selectedUser.is_confirmed_fraud ? "TRUE (Known)" : "FALSE (Unflagged)"}
                    </dd>
                  </div>
                </dl>
              )}

              {selectedMerchant && (
                <dl className="grid grid-cols-2 gap-3 text-sm">
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Monthly GMV</dt>
                    <dd className="mt-1 font-mono font-semibold text-slate-900 tabular-nums">
                      {money(selectedMerchant.monthly_gmv)}
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Chargeback Rate</dt>
                    <dd className="mt-1 font-mono font-semibold text-slate-900 tabular-nums">
                      {(selectedMerchant.chargeback_rate * 100).toFixed(2)}%
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Refund Rate</dt>
                    <dd className="mt-1 font-mono font-semibold text-slate-900 tabular-nums">
                      {(selectedMerchant.refund_rate * 100).toFixed(2)}%
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-3">
                    <dt className="text-xs text-slate-500">Rolling Reserve</dt>
                    <dd className="mt-1 font-mono font-semibold text-slate-900 tabular-nums">
                      {Math.round(selectedMerchant.reserve_pct * 100)}%
                    </dd>
                  </div>
                </dl>
              )}

              <div className="rounded-xl border border-indigo-200/80 bg-indigo-50/60 p-4">
                <div className="text-xs font-semibold text-indigo-900">
                  Next Up: Slice 2 &amp; Slice 3 Intelligence
                </div>
                <p className="mt-1 text-xs leading-relaxed text-indigo-800/80">
                  In Slice 2, clicking below will trigger real-time SQL velocity aggregation,
                  2-hop NetworkX fraud-ring graph traversal, and PyTorch/LightGBM risk scoring.
                  In Slice 3, the LangGraph multi-agent adjudicator will stream its full policy-cited verdict here.
                </p>
              </div>
            </div>

            <div className="border-t border-slate-200 p-4">
              <button
                disabled
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-slate-900 px-4 py-2.5 text-xs font-semibold text-white opacity-60"
              >
                <ShieldCheck className="h-4 w-4" />
                Run Quantitative + Multi-Agent Investigation (Slice 2)
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}