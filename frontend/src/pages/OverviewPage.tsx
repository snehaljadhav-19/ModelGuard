import { Link } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Boxes,
  CheckCircle2,
  FileText,
  GitCommitHorizontal,
  RefreshCw,
} from "lucide-react";
import { useOverviewSummary, useSystemStatus } from "../api/hooks";

import { selectedWorkflowModel, workflowSteps } from "../lib/workflow";

const FLEET_STATUS_META: Record<string, { label: string; cls: string }> = {
  healthy: {
    label: "Healthy",
    cls: "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200",
  },
  monitor: {
    label: "Monitor",
    cls: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
  },
  approval_pending: {
    label: "Approval pending",
    cls: "bg-brand-50 text-brand-700 ring-1 ring-brand-200",
  },
  investigation_required: {
    label: "Investigation req.",
    cls: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
  },
  action_required: {
    label: "Action required",
    cls: "bg-red-50 text-red-700 ring-1 ring-red-200",
  },
  pending_labels: {
    label: "Pending labels",
    cls: "bg-slate-100 text-slate-700 ring-1 ring-slate-200",
  },
  insufficient_evidence: {
    label: "Insufficient evidence",
    cls: "bg-slate-100 text-slate-800 ring-1 ring-slate-300",
  },
};

function fmtTime(iso: string): string {
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export function OverviewPage({ selectedModelId, onSelectModel }: { selectedModelId: string | null; onSelectModel: (id: string) => void }) {
  const { data: summary, isLoading, error } = useOverviewSummary();
  const { data: status } = useSystemStatus();

  const selected = selectedWorkflowModel(summary?.models ?? [], selectedModelId);
  const missing = selected?.missing_prerequisites ?? [];
  const kpis = [
    {
      label: "Registered Models",
      value: summary?.models_count ?? 0,
      sub: `${summary?.classification_models_count ?? 0} clf · ${summary?.regression_models_count ?? 0} reg`,
      icon: Boxes,
    },
    {
      label: "Active Champions",
      value: summary?.active_champions_count ?? 0,
      sub: `${summary?.versions_count ?? 0} immutable versions`,
      icon: CheckCircle2,
    },
    {
      label: "Investigation / Drift",
      value: summary?.requiring_investigation_count ?? 0,
      sub: `${summary?.recent_drift_alerts_count ?? 0} drift · ${summary?.awaiting_labels_count ?? 0} awaiting labels${
        (summary?.insufficient_evidence_count ?? 0) > 0
          ? ` · ${summary?.insufficient_evidence_count} incomplete`
          : ""
      }`,
      icon: AlertTriangle,
    },
    {
      label: "Recovery Queue",
      value: summary?.pending_candidates_count ?? 0,
      sub: `${summary?.rejected_candidates_count ?? 0} retained/rejected`,
      icon: RefreshCw,
    },
  ];

  return (
    <div className="space-y-4">
      {/* Compact Header Banner */}
      <section className="rounded-2xl bg-gradient-to-br from-navy-950 via-navy-900 to-brand-700 p-4 text-white shadow-lg">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="font-mono text-xs uppercase tracking-wider text-brand-100">
              ModelGuard Fleet Telemetry · 8/8 Modules Live
            </p>
            <h1 className="mt-1 text-2xl font-semibold tracking-tight sm:text-3xl">
              Model Monitoring Overview
            </h1>
            <p className="mt-1.5 max-w-2xl text-sm text-slate-200">
              Real persisted status across Registry, Monitoring, Drift, Reliability, Fairness,
              Diagnosis, Recovery, and Reports. Missing evaluations never inflate health status.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <Link
              to="/reports"
              className="inline-flex items-center gap-1.5 rounded-xl bg-white/15 px-3.5 py-2 text-xs font-semibold text-white ring-1 ring-white/25 hover:bg-white/25"
            >
              <FileText className="h-3.5 w-3.5" />
              Reports
            </Link>
            <Link
              to="/retraining"
              className="inline-flex items-center gap-1.5 rounded-xl bg-white px-3.5 py-2 text-xs font-semibold text-navy-950 shadow hover:bg-brand-50"
            >
              Review Recovery
              <ArrowRight className="h-3.5 w-3.5 text-brand-600" />
            </Link>
          </div>
        </div>
      </section>

      {error ? (
        <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">
          Failed to load overview summary: {error instanceof Error ? error.message : "Unknown error"}
        </div>
      ) : null}

      {/* Top KPIs */}
      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {kpis.map((card) => {
          const Icon = card.icon;
          return (
            <div
              key={card.label}
              className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  {card.label}
                </span>
                <span className="rounded-lg bg-brand-50 p-2 text-brand-600">
                  <Icon className="h-4 w-4" />
                </span>
              </div>
              <p className="mt-2 font-mono text-3xl font-semibold text-navy-950">
                {isLoading ? "…" : card.value}
              </p>
              <p className="mt-1 text-xs text-slate-500">{card.sub}</p>
            </div>
          );
        })}
      </section>

      {/* First-Time Guided Workflow (auto-shown while prerequisites are missing) */}
      {summary &&
      (summary.models_count === 0 ||
        !selected?.current_report || missing.length > 0) ? (
        <section className="rounded-2xl border border-brand-200 bg-brand-50/60 p-4 shadow-sm">
          <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
            <h2 className="text-xs font-bold uppercase tracking-wide text-brand-800">
              Guided Workflow — {selected?.name ?? "Register a model"}
            </h2>
            <span className="text-[11px] text-brand-700">
              Models without monitoring, drift, labels, and reliability are marked{" "}
              <strong>Insufficient evidence</strong> — never Healthy.
            </span>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
            {workflowSteps(selected).map((step) => (
              <Link
                key={step.label}
                to={step.route}
                onClick={() => { if (selected) onSelectModel(selected.id); }}
                className={`flex items-center justify-between gap-1.5 rounded-xl px-3 py-2 text-[11px] font-semibold transition ${
                  step.done
                    ? "bg-emerald-50 text-emerald-800 ring-1 ring-emerald-200"
                    : "bg-white text-navy-900 ring-1 ring-brand-200 hover:bg-brand-100/60"
                }`}
              >
                <span>{step.label}</span>
                {step.done ? (
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
                ) : (
                  <ArrowRight className="h-3 w-3 shrink-0 text-brand-600" />
                )}
              </Link>
            ))}
          </div>
        </section>
      ) : null}

      {/* Main Content: Fleet Health Table + Recent Activity */}
      <section className="grid grid-cols-1 items-start gap-4 xl:grid-cols-12">
        <div className="min-w-0 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm xl:col-span-8">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
                Fleet Health &amp; Recovery Outcomes
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                Categorical status with explicit evidence coverage (Monitoring · Drift ·
                Reliability · Diagnosis).
              </p>
            </div>
            <Link
              to="/diagnosis"
              className="shrink-0 whitespace-nowrap text-xs font-semibold text-brand-600 hover:underline"
            >
              AI Diagnosis →
            </Link>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="py-2.5 pr-3 font-semibold">Model</th>
                  <th className="py-2.5 pr-3 font-semibold">Status</th>
                  <th className="py-2.5 pr-3 font-semibold">Coverage</th>
                  <th className="py-2.5 pr-3 font-semibold">Recovery</th>
                  <th className="py-2.5 font-semibold">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {(summary?.models ?? []).map((m) => {
                  const st = FLEET_STATUS_META[m.fleet_status] ?? FLEET_STATUS_META.pending_labels;
                  const targetLink =
                    m.next_action?.route ??
                    (m.pending_candidates > 0
                      ? "/retraining"
                      : m.fleet_status === "investigation_required" ||
                          m.fleet_status === "action_required"
                        ? "/diagnosis"
                        : "/monitoring");
                  const actionLabel = m.next_action?.label ?? "Inspect";
                  return (
                    <tr key={m.id} className="hover:bg-slate-50">
                      <td className="py-3 pr-3">
                        <p className="font-semibold text-navy-950">{m.name}</p>
                        <p className="font-mono text-[11px] text-slate-500">
                          v{m.active_version_number ?? "—"} ·{" "}
                          {m.task_type === "regression" ? "REG" : "CLF"} · {m.total_predictions}{" "}
                          preds
                        </p>
                      </td>
                      <td className="py-3 pr-3">
                        <span
                          className={`inline-flex whitespace-nowrap rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${st.cls}`}
                        >
                          {st.label}
                        </span>
                        {(m.drift_alert_sources ?? []).length > 0 && (
                          <p className="mt-1 text-[10px] text-slate-600">
                            Drift: {m.drift_alert_sources.map((src) => src === "all" ? "aggregate (not production-specific)" : src.replace(/_/g, " ")).join(", ")}
                          </p>
                        )}
                      </td>
                      <td title={`Monitoring · Drift · Reliability (including applicable fairness) · Diagnosis. Missing: ${(m.missing_prerequisites ?? []).join(", ") || "none"}`} className="py-3 pr-3 font-mono font-semibold text-slate-700">
                        {m.evidence_coverage}
                      </td>
                      <td className="py-3 pr-3">
                        <span className="inline-block rounded-lg bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-700">
                          {m.pending_candidates > 0
                            ? "Approval pending"
                            : ({ candidate_active: "Candidate deployed", previously_approved_inactive: "Previously approved · inactive", historical_pending: "Historical pending · inactive", retain_champion: "Retain champion", none: "No recovery" } as Record<string, string>)[m.recovery_deployment_state] ?? m.recovery_deployment_state.replace(/_/g, " ")}
                        </span>
                      </td>
                      <td className="py-3">
                        <Link
                          to={targetLink}
                          onClick={() => onSelectModel(m.id)}
                          className="inline-flex items-center gap-1 whitespace-nowrap font-semibold text-brand-700 hover:underline"
                        >
                          {actionLabel}
                          <ArrowRight className="h-3 w-3" />
                        </Link>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {summary?.methodology_note ? (
            <p className="mt-4 rounded-xl bg-slate-50 px-3 py-2 text-[11px] text-slate-600 ring-1 ring-slate-200">
              <strong>Methodology:</strong> {summary.methodology_note}
            </p>
          ) : null}
        </div>

        {/* Recent Activity Feed */}
        <aside className="min-w-0 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm xl:col-span-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <GitCommitHorizontal className="h-4 w-4 text-brand-600" />
              <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
                Recent Activity
              </h2>
            </div>
            <Link
              to="/reports"
              className="text-xs font-semibold text-brand-600 hover:underline"
            >
              Timeline →
            </Link>
          </div>

          <ul className="mt-4 space-y-2.5">
            {(summary?.recent_activity ?? []).slice(0, 6).map((evt) => (
              <li
                key={evt.id}
                className="rounded-xl border border-slate-100 bg-slate-50/70 p-3 text-xs"
              >
                <p className="font-semibold text-navy-950">{evt.model_name}</p>
                <p className="mt-0.5 text-slate-700">{evt.summary}</p>
                <p className="mt-1 font-mono text-[10px] text-slate-400">
                  {fmtTime(evt.created_at)} · {evt.actor}
                </p>
              </li>
            ))}
          </ul>

          <div className="mt-4 flex items-center justify-between rounded-xl bg-brand-50/70 px-3 py-2 text-[11px] text-brand-900 ring-1 ring-brand-100">
            <span className="inline-flex items-center gap-1.5 font-medium">
              <Activity className="h-3.5 w-3.5 text-brand-600" />
              AI Diagnosis mode
            </span>
            <span className="font-mono font-semibold">
              {status?.ai_diagnosis_mode ?? "loading"}
            </span>
          </div>
        </aside>
      </section>
    </div>
  );
}
