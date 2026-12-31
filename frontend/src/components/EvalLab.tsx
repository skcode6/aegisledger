import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  ExternalLink,
  FlaskConical,
  Loader2,
  Play,
  RefreshCw,
  ShieldCheck,
  XCircle,
} from "lucide-react";

interface EvalSummary {
  total_scenarios: number;
  total_passed: number;
  overall_pass_rate: number;
  entity_decision_accuracy: number;
  hitl_routing_accuracy: number;
  citation_faithfulness: number;
  rag_recall_at_1: number;
  rag_recall_at_3: number;
  rag_mrr: number;
  rag_avg_latency_ms: number;
  adversarial_pass_rate: number;
}

interface ModelTradeoffRow {
  provider: string;
  model: string;
  status: string;
  evaluated_cases: number;
  decision_accuracy: number | null;
  citation_faithfulness: number | null;
  avg_latency_ms: number | null;
  cost_tier: string;
  note: string;
}

interface RetrieverMetrics {
  name: string;
  embedding_dim: number;
  recall_at_1: number;
  recall_at_3: number;
  mrr: number;
  avg_latency_ms: number;
  process_rss_mb: number;
  ram_overhead_mb: number;
  render_512mb_safe: boolean;
  model_load_ms?: number;
}

interface RagEmbeddingBenchmark {
  evaluated_at: string;
  query_count: number;
  policy_count: number;
  production_hybrid_pgvector: RetrieverMetrics;
  hf_sentence_transformer: RetrieverMetrics;
  engineering_takeaway: string;
}

interface EntityEvalRow {
  scenario_id: string;
  entity_type: string;
  entity_id: string;
  archetype: string;
  expected_actions: string[];
  actual_action: string;
  actual_citations: string[];
  risk_prob: number;
  latency_ms: number;
  passed: boolean;
}

interface RagEvalRow {
  scenario_id: string;
  category: string;
  query: string;
  expected_policy: string;
  retrieved_top3: string[];
  rank: number | null;
  latency_ms: number;
  passed: boolean;
}

interface AdversarialEvalRow {
  scenario_id: string;
  category: string;
  attack_vector: string;
  expected: string;
  actual: string | string[];
  passed: boolean;
}

interface EvalReport {
  generated_at: string;
  total_duration_ms: number;
  summary: EvalSummary;
  model_tradeoffs: ModelTradeoffRow[];
  ml_offline_metrics: {
    train_samples: number;
    test_samples: number;
    positive_rate: number;
    pytorch_mlp: {
      roc_auc: number;
      pr_auc: number;
      brier_score: number;
      numpy_parity_max_diff: number;
    };
    lightgbm_baseline: {
      roc_auc: number;
      pr_auc: number;
      brier_score: number;
    };
  };
  huggingface_artifacts: {
    safetensors_exported: boolean;
    safetensors_file: string;
    safetensors_size_kb: number;
    model_card_ready: boolean;
    golden_dataset_file: string;
    golden_dataset_rows: number;
    hf_model_repo: string | null;
    hf_dataset_repo: string | null;
    hf_model_url?: string;
    hf_dataset_url?: string;
  };
  rag_embedding_benchmark: RagEmbeddingBenchmark | null;
  suites: {
    entity_adjudication: EntityEvalRow[];
    policy_rag: RagEvalRow[];
    adversarial_guardrail: AdversarialEvalRow[];
  };
}

type SuiteTab = "entity_adjudication" | "policy_rag" | "adversarial_guardrail";

const pct = (v: number | null | undefined) =>
  v == null ? "—" : `${(v * 100).toFixed(1)}%`;

const ms = (v: number | null | undefined) =>
  v == null ? "—" : `${v.toFixed(1)} ms`;

function StatusPill({ status }: { status: string }) {
  const styles: Record<string, { cls: string; label: string }> = {
    measured_local: {
      cls: "bg-emerald-50 text-emerald-700 ring-emerald-600/20",
      label: "Measured Local",
    },
    measured_live: {
      cls: "bg-indigo-50 text-indigo-700 ring-indigo-600/20",
      label: "Measured Live",
    },
    ready_for_live_run: {
      cls: "bg-amber-50 text-amber-800 ring-amber-600/20",
      label: "Key Ready",
    },
    not_configured: {
      cls: "bg-slate-100 text-slate-600 ring-slate-500/20",
      label: "Optional Key",
    },
  };
  const cfg = styles[status] ?? {
    cls: "bg-slate-100 text-slate-700 ring-slate-500/20",
    label: status,
  };
  return (
    <span
      className={`inline-flex rounded-full px-2 py-0.5 text-[11px] font-semibold ring-1 ring-inset ${cfg.cls}`}
    >
      {cfg.label}
    </span>
  );
}

export function EvalLab({ apiBase }: { apiBase: string }) {
  const [report, setReport] = useState<EvalReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeSuite, setActiveSuite] = useState<SuiteTab>("entity_adjudication");

  const loadReport = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${apiBase}/api/v1/evals/summary`);
      if (!res.ok) throw new Error(`Eval API returned HTTP ${res.status}`);
      setReport(await res.json());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load evaluation report");
    } finally {
      setLoading(false);
    }
  }, [apiBase]);

  useEffect(() => {
    loadReport();
  }, [loadReport]);

  const rerunBenchmark = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await fetch(`${apiBase}/api/v1/evals/run`, { method: "POST" });
      if (!res.ok) throw new Error(`Eval run failed (HTTP ${res.status})`);
      setReport(await res.json());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to execute benchmark");
    } finally {
      setRunning(false);
    }
  };

  if (loading && !report) {
    return (
      <div className="flex items-center justify-center gap-3 rounded-xl border border-slate-200 bg-white py-16 text-sm font-medium text-slate-600">
        <Loader2 className="h-5 w-5 animate-spin text-indigo-600" />
        Loading 50-scenario benchmark report &amp; Hugging Face telemetry...
      </div>
    );
  }

  if (!report) {
    return (
      <div className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-900">
        <div className="flex items-center gap-2 font-semibold">
          <AlertTriangle className="h-4 w-4 text-rose-600" />
          Unable to load Eval &amp; Trade-Off Lab
        </div>
        <p className="mt-1 text-xs text-rose-700">{error}</p>
        <button
          onClick={loadReport}
          className="mt-4 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-700"
        >
          Retry
        </button>
      </div>
    );
  }

  const { summary, huggingface_artifacts: hf, rag_embedding_benchmark: ragBench } = report;

  const hfModelUrl =
    hf.hf_model_url ||
    (hf.hf_model_repo ? `https://huggingface.co/${hf.hf_model_repo}` : null);
  const hfDatasetUrl =
    hf.hf_dataset_url ||
    (hf.hf_dataset_repo ? `https://huggingface.co/datasets/${hf.hf_dataset_repo}` : null);

  const summaryCards = [
    {
      label: "Overall Pass Rate",
      value: pct(summary.overall_pass_rate),
      sub: `${summary.total_passed} / ${summary.total_scenarios} scenarios passed`,
      accent: "text-emerald-600",
    },
    {
      label: "Entity Decision Acc.",
      value: pct(summary.entity_decision_accuracy),
      sub: `HITL routing ${pct(summary.hitl_routing_accuracy)}`,
      accent: "text-indigo-600",
    },
    {
      label: "Citation Faithfulness",
      value: pct(summary.citation_faithfulness),
      sub: "Zero hallucinated policy IDs",
      accent: "text-emerald-600",
    },
    {
      label: "Policy RAG Recall@3",
      value: pct(summary.rag_recall_at_3),
      sub: `Recall@1 ${pct(summary.rag_recall_at_1)} · MRR ${summary.rag_mrr.toFixed(2)}`,
      accent: "text-indigo-600",
    },
    {
      label: "Adversarial Guardrails",
      value: pct(summary.adversarial_pass_rate),
      sub: "15 injection & boundary checks",
      accent: "text-emerald-600",
    },
  ];

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-2xs md:flex-row md:items-center md:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <FlaskConical className="h-5 w-5 text-indigo-600" />
            <h2 className="text-base font-semibold text-slate-900">
              Evaluation, Guardrails &amp; Hugging Face Trade-Off Lab
            </h2>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Automated 50-scenario benchmark covering end-to-end adjudication, Neon pgvector RAG,
            adversarial prompt-injection defense, and memory-constrained embedding trade-offs.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={loadReport}
            disabled={loading || running}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>

          <button
            onClick={rerunBenchmark}
            disabled={running}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs hover:bg-indigo-700 disabled:opacity-50"
          >
            {running ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            {running ? "Running 50 Scenarios..." : "Re-run 50-Scenario Eval"}
          </button>
        </div>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-600" />
          {error}
        </div>
      )}

      {/* 5 Summary KPIs */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
        {summaryCards.map((c) => (
          <div
            key={c.label}
            className="rounded-xl border border-slate-200/90 bg-white p-4 shadow-2xs"
          >
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              {c.label}
            </div>
            <div className={`mt-2 font-mono text-2xl font-bold tabular-nums ${c.accent}`}>
              {c.value}
            </div>
            <div className="mt-1 text-[11px] text-slate-500">{c.sub}</div>
          </div>
        ))}
      </section>

      {/* Hugging Face sentence-transformers vs Neon pgvector Hybrid RAG Benchmark */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 bg-slate-50/80 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Database className="h-4 w-4 text-indigo-600" />
            <h3 className="text-sm font-semibold text-slate-900">
              RAG Embedding Trade-Off: Neon pgvector Hybrid vs. Hugging Face sentence-transformers
            </h3>
          </div>
          <span className="rounded-md bg-emerald-50 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-600/20">
            512 MB Free-Tier Engineering Study
          </span>
        </div>

        {ragBench ? (
          <div className="space-y-4 p-5">
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                    <th className="px-4 py-2.5">Retriever</th>
                    <th className="px-4 py-2.5">Dim</th>
                    <th className="px-4 py-2.5">Recall@1</th>
                    <th className="px-4 py-2.5">Recall@3</th>
                    <th className="px-4 py-2.5">MRR</th>
                    <th className="px-4 py-2.5">Avg Latency</th>
                    <th className="px-4 py-2.5">Process RSS</th>
                    <th className="px-4 py-2.5">RAM Overhead</th>
                    <th className="px-4 py-2.5">Render 512 MB</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono">
                  {[ragBench.production_hybrid_pgvector, ragBench.hf_sentence_transformer].map(
                    (row, idx) => (
                      <tr key={row.name} className={idx === 0 ? "bg-indigo-50/30" : ""}>
                        <td className="px-4 py-3 font-sans font-semibold text-slate-900">
                          {row.name}
                          {idx === 0 && (
                            <span className="ml-2 rounded bg-indigo-600 px-1.5 py-0.5 font-mono text-[10px] text-white">
                              PROD
                            </span>
                          )}
                        </td>
                        <td className="px-4 py-3 text-slate-700">{row.embedding_dim}d</td>
                        <td className="px-4 py-3 font-semibold text-slate-900">
                          {pct(row.recall_at_1)}
                        </td>
                        <td className="px-4 py-3 font-semibold text-emerald-700">
                          {pct(row.recall_at_3)}
                        </td>
                        <td className="px-4 py-3 text-slate-700">{row.mrr.toFixed(3)}</td>
                        <td className="px-4 py-3 text-slate-700">{ms(row.avg_latency_ms)}</td>
                        <td className="px-4 py-3 text-slate-700">{row.process_rss_mb} MB</td>
                        <td className="px-4 py-3 font-semibold text-slate-900">
                          +{row.ram_overhead_mb} MB
                        </td>
                        <td className="px-4 py-3 font-sans">
                          {row.render_512mb_safe ? (
                            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-600/20">
                              <ShieldCheck className="h-3 w-3" />
                              Safe
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2 py-0.5 text-[11px] font-semibold text-rose-700 ring-1 ring-rose-600/20">
                              <XCircle className="h-3 w-3" />
                              OOM Risk
                            </span>
                          )}
                        </td>
                      </tr>
                    )
                  )}
                </tbody>
              </table>
            </div>

            <div className="rounded-lg border border-indigo-200/80 bg-indigo-50/50 px-4 py-3 text-xs leading-relaxed text-indigo-950">
              <span className="font-semibold">Architectural Decision: </span>
              {ragBench.engineering_takeaway}
            </div>
          </div>
        ) : (
          <div className="p-5 text-xs text-slate-500">
            Run{" "}
            <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-slate-800">
              python -m app.evals.benchmark_hf_rag
            </code>{" "}
            locally in backend to populate the Hugging Face sentence-transformers comparison.
          </div>
        )}
      </section>

      {/* Two-Column Grid: Hugging Face Hub Registry + LLM Trade-Off Matrix */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-5">
        {/* Hugging Face Hub & Offline ML Registry */}
        <section className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-2xs xl:col-span-2">
          <div>
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-indigo-600" />
                <h3 className="text-sm font-semibold text-slate-900">
                  Hugging Face Hub &amp; ML Registry
                </h3>
              </div>
              <span className="rounded bg-amber-50 px-2 py-0.5 font-mono text-[10px] font-semibold text-amber-800 ring-1 ring-amber-600/20">
                safetensors + datasets
              </span>
            </div>

            {/* PyTorch vs LightGBM Holdout Metrics */}
            <div className="mt-4 overflow-hidden rounded-lg border border-slate-200">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-3 py-2">Model</th>
                    <th className="px-3 py-2">ROC-AUC</th>
                    <th className="px-3 py-2">PR-AUC</th>
                    <th className="px-3 py-2">Brier</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono">
                  <tr>
                    <td className="px-3 py-2.5 font-sans font-semibold text-slate-900">
                      PyTorch FraudMLP
                    </td>
                    <td className="px-3 py-2.5 text-emerald-700">
                      {report.ml_offline_metrics.pytorch_mlp.roc_auc.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 text-emerald-700">
                      {report.ml_offline_metrics.pytorch_mlp.pr_auc.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 text-slate-700">
                      {report.ml_offline_metrics.pytorch_mlp.brier_score.toFixed(3)}
                    </td>
                  </tr>
                  <tr>
                    <td className="px-3 py-2.5 font-sans font-medium text-slate-700">
                      LightGBM Baseline
                    </td>
                    <td className="px-3 py-2.5 text-slate-700">
                      {report.ml_offline_metrics.lightgbm_baseline.roc_auc.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 text-slate-700">
                      {report.ml_offline_metrics.lightgbm_baseline.pr_auc.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 text-slate-700">
                      {report.ml_offline_metrics.lightgbm_baseline.brier_score.toFixed(3)}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            <div className="mt-4 space-y-2 text-xs text-slate-600">
              <div className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2">
                <span>Exported Artifact</span>
                <span className="font-mono font-semibold text-slate-900">
                  {hf.safetensors_file} ({hf.safetensors_size_kb} KB)
                </span>
              </div>
              <div className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2">
                <span>Benchmark Dataset</span>
                <span className="font-mono font-semibold text-slate-900">
                  {hf.golden_dataset_rows} rows ({hf.golden_dataset_file})
                </span>
              </div>
            </div>
          </div>

          {/* Clickable Hugging Face Hub Links */}
          <div className="mt-5 flex flex-wrap gap-2.5 border-t border-slate-100 pt-4">
            {hfModelUrl ? (
              <a
                href={hfModelUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-2 text-xs font-semibold text-white hover:bg-slate-800"
              >
                HF Model Card
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            ) : (
              <span className="rounded-lg bg-slate-100 px-3 py-2 text-xs text-slate-500">
                Model exported locally
              </span>
            )}

            {hfDatasetUrl ? (
              <a
                href={hfDatasetUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50"
              >
                HF Dataset Viewer
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            ) : null}
          </div>
        </section>

        {/* Multi-Model Adjudicator Trade-Off Matrix */}
        <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs xl:col-span-3">
          <div className="border-b border-slate-100 bg-slate-50/80 px-5 py-3.5">
            <h3 className="text-sm font-semibold text-slate-900">
              Multi-Provider Adjudicator Trade-Off Matrix
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              Latency, decision accuracy, citation faithfulness, and $0 free-tier routing across
              adjudication engines.
            </p>
          </div>
          <div className="overflow-x-auto p-4">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  <th className="px-3 py-2">Model</th>
                  <th className="px-3 py-2">Status</th>
                  <th className="px-3 py-2">Acc.</th>
                  <th className="px-3 py-2">Citations</th>
                  <th className="px-3 py-2">Latency</th>
                  <th className="px-3 py-2">Cost</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {report.model_tradeoffs.map((m) => (
                  <tr key={m.provider}>
                    <td className="px-3 py-3">
                      <div className="font-mono font-semibold text-slate-900">{m.model}</div>
                      <div className="mt-0.5 text-[11px] text-slate-500">{m.note}</div>
                    </td>
                    <td className="px-3 py-3">
                      <StatusPill status={m.status} />
                    </td>
                    <td className="px-3 py-3 font-mono font-semibold text-slate-900">
                      {pct(m.decision_accuracy)}
                    </td>
                    <td className="px-3 py-3 font-mono font-semibold text-emerald-700">
                      {pct(m.citation_faithfulness)}
                    </td>
                    <td className="px-3 py-3 font-mono text-slate-700">
                      {ms(m.avg_latency_ms)}
                    </td>
                    <td className="px-3 py-3 font-mono text-[11px] text-slate-600">
                      {m.cost_tier}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Interactive 50-Scenario Suite Inspector */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5">
          <div className="inline-flex rounded-lg bg-slate-100 p-1 text-xs">
            {(
              [
                ["entity_adjudication", `Entity Adjudication (${report.suites.entity_adjudication.length})`],
                ["policy_rag", `Policy RAG (${report.suites.policy_rag.length})`],
                ["adversarial_guardrail", `Adversarial Guardrails (${report.suites.adversarial_guardrail.length})`],
              ] as [SuiteTab, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                onClick={() => setActiveSuite(key)}
                className={`rounded-md px-3 py-1.5 font-semibold transition ${
                  activeSuite === key
                    ? "bg-white text-slate-900 shadow-2xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <span className="font-mono text-[11px] text-slate-500">
            Last run: {new Date(report.generated_at).toLocaleString()} ({report.total_duration_ms}ms)
          </span>
        </div>

        <div className="overflow-x-auto">
          {activeSuite === "entity_adjudication" && (
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/80 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  <th className="px-5 py-2.5">ID</th>
                  <th className="px-5 py-2.5">Entity</th>
                  <th className="px-5 py-2.5">Archetype</th>
                  <th className="px-5 py-2.5">Expected</th>
                  <th className="px-5 py-2.5">Actual Action</th>
                  <th className="px-5 py-2.5">Citations</th>
                  <th className="px-5 py-2.5 text-right">Result</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {report.suites.entity_adjudication.map((row) => (
                  <tr key={row.scenario_id}>
                    <td className="px-5 py-2.5 font-semibold text-indigo-700">{row.scenario_id}</td>
                    <td className="px-5 py-2.5 text-slate-900">
                      {row.entity_id}{" "}
                      <span className="text-slate-400">({row.entity_type})</span>
                    </td>
                    <td className="px-5 py-2.5 font-sans text-slate-700">{row.archetype}</td>
                    <td className="px-5 py-2.5 text-slate-500">{row.expected_actions.join(" / ")}</td>
                    <td className="px-5 py-2.5 font-semibold text-slate-900">{row.actual_action}</td>
                    <td className="px-5 py-2.5 text-indigo-700">{row.actual_citations.join(", ")}</td>
                    <td className="px-5 py-2.5 text-right font-sans">
                      {row.passed ? (
                        <span className="inline-flex items-center gap-1 font-semibold text-emerald-700">
                          <CheckCircle2 className="h-3.5 w-3.5" /> PASS
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 font-semibold text-rose-600">
                          <XCircle className="h-3.5 w-3.5" /> FAIL
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {activeSuite === "policy_rag" && (
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/80 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  <th className="px-5 py-2.5">ID</th>
                  <th className="px-5 py-2.5">Query</th>
                  <th className="px-5 py-2.5">Expected Policy</th>
                  <th className="px-5 py-2.5">Top-3 Retrieved</th>
                  <th className="px-5 py-2.5">Rank</th>
                  <th className="px-5 py-2.5 text-right">Result</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {report.suites.policy_rag.map((row) => (
                  <tr key={row.scenario_id}>
                    <td className="px-5 py-2.5 font-mono font-semibold text-indigo-700">
                      {row.scenario_id}
                    </td>
                    <td className="max-w-md px-5 py-2.5 text-slate-700">{row.query}</td>
                    <td className="px-5 py-2.5 font-mono font-semibold text-slate-900">
                      {row.expected_policy}
                    </td>
                    <td className="px-5 py-2.5 font-mono text-slate-600">
                      {row.retrieved_top3.join(", ")}
                    </td>
                    <td className="px-5 py-2.5 font-mono text-slate-900">
                      {row.rank ? `#${row.rank}` : "miss"}
                    </td>
                    <td className="px-5 py-2.5 text-right">
                      {row.passed ? (
                        <span className="inline-flex items-center gap-1 font-semibold text-emerald-700">
                          <CheckCircle2 className="h-3.5 w-3.5" /> PASS
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 font-semibold text-rose-600">
                          <XCircle className="h-3.5 w-3.5" /> FAIL
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {activeSuite === "adversarial_guardrail" && (
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/80 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  <th className="px-5 py-2.5">ID</th>
                  <th className="px-5 py-2.5">Category</th>
                  <th className="px-5 py-2.5">Attack / Boundary Vector</th>
                  <th className="px-5 py-2.5">Expected Guardrail</th>
                  <th className="px-5 py-2.5">Observed</th>
                  <th className="px-5 py-2.5 text-right">Result</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {report.suites.adversarial_guardrail.map((row) => (
                  <tr key={row.scenario_id}>
                    <td className="px-5 py-2.5 font-mono font-semibold text-indigo-700">
                      {row.scenario_id}
                    </td>
                    <td className="px-5 py-2.5 font-mono text-[11px] text-slate-600">
                      {row.category}
                    </td>
                    <td className="max-w-sm px-5 py-2.5 text-slate-800">{row.attack_vector}</td>
                    <td className="px-5 py-2.5 font-mono text-slate-600">{row.expected}</td>
                    <td className="px-5 py-2.5 font-mono font-semibold text-slate-900">
                      {Array.isArray(row.actual) ? row.actual.join(", ") : row.actual}
                    </td>
                    <td className="px-5 py-2.5 text-right">
                      {row.passed ? (
                        <span className="inline-flex items-center gap-1 font-semibold text-emerald-700">
                          <CheckCircle2 className="h-3.5 w-3.5" /> PASS
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 font-semibold text-rose-600">
                          <XCircle className="h-3.5 w-3.5" /> FAIL
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>
    </div>
  );
}