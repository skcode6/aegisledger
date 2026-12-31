import { useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  Bot,
  CheckCircle2,
  Clock,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Terminal,
  UserCheck,
} from "lucide-react";

export interface ToolTraceEntry {
  tool: string;
  arguments: Record<string, unknown>;
  summary: string;
  latency_ms: number;
}

export interface AdjudicationMemo {
  recommended_action: string;
  confidence: number;
  executive_summary: string;
  detailed_rationale: string;
  citations: string[];
  next_steps: string[];
}

export interface RiskCaseItem {
  case_id: string;
  entity_id: string;
  entity_type: "user" | "merchant";
  entity_name: string;
  risk_score: number;
  recommended_action: string;
  final_action: string | null;
  requires_hitl: boolean;
  hitl_status: string;
  provider_used: string;
  model_used: string;
  total_latency_ms: number;
  citations: string[];
  memo: AdjudicationMemo;
  tool_trace: ToolTraceEntry[];
  analyst_note: string | null;
  reviewed_by: string | null;
  created_at: string | null;
  reviewed_at: string | null;
}

interface HitlQueueProps {
  apiBase: string;
  cases: RiskCaseItem[];
  loading: boolean;
  onRefresh: () => void;
  onCaseResolved: (updated: RiskCaseItem) => void;
}

type StatusFilter = "all" | "pending_review" | "frozen" | "approved" | "overridden" | "auto_closed";

function statusStyle(status: string): { cls: string; label: string } {
  const map: Record<string, { cls: string; label: string }> = {
    pending_review: {
      cls: "bg-amber-50 text-amber-800 ring-amber-600/25",
      label: "Pending Analyst Review",
    },
    frozen: {
      cls: "bg-rose-50 text-rose-700 ring-rose-600/25",
      label: "Freeze Confirmed",
    },
    approved: {
      cls: "bg-emerald-50 text-emerald-700 ring-emerald-600/25",
      label: "Control Confirmed",
    },
    overridden: {
      cls: "bg-indigo-50 text-indigo-700 ring-indigo-600/25",
      label: "Analyst Overridden",
    },
    auto_closed: {
      cls: "bg-slate-100 text-slate-700 ring-slate-500/20",
      label: "Auto-Closed",
    },
  };
  return map[status] ?? { cls: "bg-slate-100 text-slate-700 ring-slate-500/20", label: status };
}

export function HitlQueue({
  apiBase,
  cases,
  loading,
  onRefresh,
  onCaseResolved,
}: HitlQueueProps) {
  const [filter, setFilter] = useState<StatusFilter>("all");
  const [notes, setNotes] = useState<Record<string, string>>({});
  const [reviewers, setReviewers] = useState<Record<string, string>>({});
  const [submittingId, setSubmittingId] = useState<string | null>(null);
  const [resolveError, setResolveError] = useState<string | null>(null);

  const visibleCases = cases.filter((c) => (filter === "all" ? true : c.hitl_status === filter));
  const pendingCount = cases.filter((c) => c.hitl_status === "pending_review").length;

  const submitResolution = async (
    item: RiskCaseItem,
    decision: "confirm_freeze" | "confirm_reserve" | "override_approve"
  ) => {
    const note =
      (notes[item.case_id] ?? "").trim() ||
      (decision === "override_approve"
        ? "Analyst verified supplemental KYC/merchant records and approved override."
        : `Confirmed ${item.recommended_action} per cited risk policy controls.`);
    const reviewer = (reviewers[item.case_id] ?? "").trim() || "Lead Risk Analyst";

    setSubmittingId(item.case_id);
    setResolveError(null);
    try {
      const res = await fetch(`${apiBase}/api/v1/cases/${item.case_id}/resolve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decision,
          analyst_note: note,
          reviewed_by: reviewer,
        }),
      });
      if (!res.ok) throw new Error(`Failed to resolve case (HTTP ${res.status})`);
      const updated: RiskCaseItem = await res.json();
      onCaseResolved(updated);
    } catch (err) {
      setResolveError(err instanceof Error ? err.message : "Resolution failed");
    } finally {
      setSubmittingId(null);
    }
  };

  return (
    <div className="space-y-5">
      {/* Header Strip */}
      <div className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-2xs md:flex-row md:items-center md:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-base font-semibold text-slate-900">
              Audit Trail &amp; HITL Escalation Queue
            </h2>
            <span className="rounded-full bg-amber-50 px-2.5 py-0.5 font-mono text-xs font-semibold text-amber-800 ring-1 ring-amber-600/20">
              {pendingCount} pending
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            High-risk freezes, rolling reserves, and manual reviews pause here for human analyst
            sign-off and compliance audit logging in Neon PostgreSQL.
          </p>
        </div>

        <button
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex items-center gap-1.5 self-start rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50 md:self-auto"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh Queue
        </button>
      </div>

      {/* Filter Bar */}
      <div className="flex flex-wrap items-center gap-2">
        {(
          [
            ["all", "All Cases"],
            ["pending_review", "Pending Review"],
            ["frozen", "Frozen"],
            ["approved", "Confirmed"],
            ["overridden", "Overridden"],
            ["auto_closed", "Auto-Closed"],
          ] as [StatusFilter, string][]
        ).map(([key, label]) => (
          <button
            key={key}
            onClick={() => setFilter(key)}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              filter === key
                ? "bg-slate-900 text-white shadow-2xs"
                : "border border-slate-200 bg-white text-slate-600 hover:bg-slate-50"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {resolveError && (
        <div className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-600" />
          {resolveError}
        </div>
      )}

      {/* Case List */}
      {visibleCases.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white p-12 text-center">
          <Clock className="mx-auto h-8 w-8 text-slate-300" />
          <div className="mt-3 text-sm font-semibold text-slate-800">
            No cases match this filter yet
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Open any customer or merchant in the Risk Workbench and click &ldquo;Run Multi-Agent
            Policy Adjudicator&rdquo; to generate an auditable case.
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          {visibleCases.map((item) => {
            const st = statusStyle(item.hitl_status);
            const isPending = item.hitl_status === "pending_review";
            const isBusy = submittingId === item.case_id;
            const confirmDecision = item.recommended_action.includes("freeze")
              ? "confirm_freeze"
              : "confirm_reserve";

            return (
              <div
                key={item.case_id}
                className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs"
              >
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 bg-slate-50/70 px-5 py-3">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <span className="font-mono text-xs font-bold text-indigo-700">
                      {item.case_id}
                    </span>
                    <span className="text-slate-300">·</span>
                    <span className="font-mono text-xs font-semibold text-slate-800">
                      {item.entity_id}
                    </span>
                    <span className="text-xs font-medium text-slate-700">{item.entity_name}</span>
                    <span
                      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ring-1 ring-inset ${st.cls}`}
                    >
                      {st.label}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-slate-500">
                    <span className="inline-flex items-center gap-1">
                      <Bot className="h-3.5 w-3.5 text-indigo-500" />
                      {item.model_used}
                    </span>
                    <span>{item.total_latency_ms}ms</span>
                    <span className="font-semibold text-slate-800">
                      Risk {(item.risk_score * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>

                <div className="space-y-4 p-5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded bg-slate-900 px-2 py-0.5 font-mono text-[11px] font-semibold uppercase text-white">
                      Agent: {item.recommended_action}
                    </span>
                    {item.final_action && (
                      <span className="rounded bg-emerald-600 px-2 py-0.5 font-mono text-[11px] font-semibold uppercase text-white">
                        Final: {item.final_action}
                      </span>
                    )}
                    {item.citations.map((cid) => (
                      <span
                        key={cid}
                        className="inline-flex items-center gap-1 rounded-md bg-indigo-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-indigo-700 ring-1 ring-indigo-600/20"
                      >
                        <BookOpen className="h-3 w-3" />
                        {cid}
                      </span>
                    ))}
                  </div>

                  <div>
                    <p className="text-sm font-medium text-slate-900">
                      {item.memo.executive_summary}
                    </p>
                    <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                      {item.memo.detailed_rationale}
                    </p>
                  </div>

                  {/* Compact MCP Tool Trace */}
                  <div className="flex flex-wrap items-center gap-2 rounded-lg bg-slate-50 px-3 py-2 text-[11px] text-slate-600">
                    <Terminal className="h-3.5 w-3.5 text-slate-400" />
                    <span className="font-semibold text-slate-700">MCP Trace:</span>
                    {item.tool_trace.map((t, idx) => (
                      <span key={`${t.tool}-${idx}`} className="font-mono">
                        {t.tool} ({t.latency_ms}ms){idx < item.tool_trace.length - 1 ? " →" : ""}
                      </span>
                    ))}
                  </div>

                  {/* HITL Sign-Off Form or Resolved Record */}
                  {isPending ? (
                    <div className="rounded-xl border border-amber-200/80 bg-amber-50/40 p-4">
                      <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-900">
                        <UserCheck className="h-4 w-4 text-amber-700" />
                        Human Analyst Sign-Off Required
                      </div>
                      <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-3">
                        <input
                          type="text"
                          value={reviewers[item.case_id] ?? "Lead Risk Analyst"}
                          onChange={(e) =>
                            setReviewers((prev) => ({ ...prev, [item.case_id]: e.target.value }))
                          }
                          placeholder="Reviewer name"
                          className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
                        />
                        <input
                          type="text"
                          value={notes[item.case_id] ?? ""}
                          onChange={(e) =>
                            setNotes((prev) => ({ ...prev, [item.case_id]: e.target.value }))
                          }
                          placeholder="Audit rationale (e.g., Verified 2-hop mule ring; SAR filed)"
                          className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none md:col-span-2"
                        />
                      </div>
                      <div className="mt-3 flex flex-wrap items-center gap-2.5">
                        <button
                          onClick={() => submitResolution(item, confirmDecision)}
                          disabled={isBusy}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
                        >
                          {isBusy ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <ShieldAlert className="h-3.5 w-3.5" />
                          )}
                          {confirmDecision === "confirm_freeze"
                            ? "Confirm Freeze & File Audit"
                            : "Confirm Reserve / Control"}
                        </button>

                        <button
                          onClick={() => submitResolution(item, "override_approve")}
                          disabled={isBusy}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-600/30 bg-white px-3.5 py-1.5 text-xs font-semibold text-emerald-700 hover:bg-emerald-50 disabled:opacity-50"
                        >
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          Override &amp; Approve
                        </button>
                      </div>
                    </div>
                  ) : item.reviewed_by ? (
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-emerald-200/70 bg-emerald-50/50 px-4 py-2.5 text-xs text-emerald-900">
                      <div className="flex items-center gap-2">
                        <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                        <span className="font-semibold">Signed off by {item.reviewed_by}:</span>
                        <span>{item.analyst_note}</span>
                      </div>
                    </div>
                  ) : null}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}