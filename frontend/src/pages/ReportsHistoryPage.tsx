import { useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Download,
  FileText,
  GitCommitHorizontal,
  Printer,
  ShieldCheck,
} from "lucide-react";
import { getStoredAdminToken } from "../api/client";
import {
  useAuditLogs,
  useDeploymentTimeline,
  useGenerateReport,
  useModelDetail,
  useModels,
  useReports,
} from "../api/hooks";

interface ReportsHistoryPageProps {
  selectedModelId: string | null;
  onSelectModel: (id: string | null) => void;
}

const TEMPLATE_OPTIONS = [
  { value: "executive_governance", label: "Executive Governance" },
  { value: "model_health", label: "Model Health" },
  { value: "drift_analysis", label: "Drift Analysis" },
  { value: "fairness_reliability", label: "Fairness & Reliability" },
] as const;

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

export function ReportsHistoryPage({ selectedModelId, onSelectModel }: ReportsHistoryPageProps) {
  const { data: models } = useModels();
  const activeModelId = selectedModelId ?? models?.[0]?.id ?? null;

  useEffect(() => {
    if (!selectedModelId && models?.[0]?.id) {
      onSelectModel(models[0].id);
    }
  }, [selectedModelId, models, onSelectModel]);

  const [tab, setTab] = useState<"reports" | "history">("reports");
  const [templateType, setTemplateType] = useState<
    "model_health" | "drift_analysis" | "fairness_reliability" | "executive_governance"
  >("executive_governance");
  const [detailLevel, setDetailLevel] = useState<"executive" | "technical">("executive");
  const [reportFormat, setReportFormat] = useState<"html" | "json" | "csv">("html");
  const [sourceType, setSourceType] = useState<
    "all" | "production" | "benchmark_replay" | "simulated_drift"
  >("all");
  const [versionId, setVersionId] = useState("");
  const [filterByModel, setFilterByModel] = useState(true);
  const [statusMsg, setStatusMsg] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  const { data: modelDetail } = useModelDetail(activeModelId);
  const scopeModelId = filterByModel ? activeModelId : null;
  const { data: reports } = useReports(scopeModelId);
  const { data: timeline } = useDeploymentTimeline(scopeModelId);
  const { data: auditLogs } = useAuditLogs(scopeModelId);
  const genMutation = useGenerateReport();

  useEffect(() => {
    setVersionId("");
    setStatusMsg(null);
  }, [activeModelId]);

  const apiBase = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";

  const handleGenerate = () => {
    if (!activeModelId) return;
    setStatusMsg(null);
    genMutation.mutate(
      {
        modelId: activeModelId,
        payload: {
          model_version_id: versionId || null,
          template_type: templateType,
          detail_level: detailLevel,
          report_format: reportFormat,
          source_type: sourceType,
          window_label: "all",
        },
      },
      {
        onSuccess: (r) => {
          setStatusMsg({
            kind: "ok",
            text: `Generated ${r.report_format.toUpperCase()} report (SHA-256 ${r.artifact_sha256.slice(0, 12)}…).`,
          });
        },
        onError: (err) => {
          setStatusMsg({
            kind: "err",
            text: err instanceof Error ? err.message : "Failed to generate report.",
          });
        },
      }
    );
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-brand-600/10 text-brand-700">
              <FileText className="h-4 w-4" />
            </span>
            <h1 className="text-2xl font-bold tracking-tight text-navy-950">
              Reports &amp; Deployment History
            </h1>
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Reproducible SHA-256-verified snapshots (JSON, formula-safe CSV, print-ready HTML/PDF)
            and immutable deployment &amp; audit timelines.
          </p>
        </div>

        <label className="inline-flex w-fit items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-navy-900">
          <input
            type="checkbox"
            checked={filterByModel}
            onChange={(e) => setFilterByModel(e.target.checked)}
            className="accent-brand-600"
          />
          Scope to active model
        </label>
      </div>

      {/* Tabs */}
      <div className="flex flex-wrap gap-2 border-b border-slate-200 pb-3">
        {[
          { id: "reports", label: "Exportable Reports", icon: FileText },
          { id: "history", label: "Deployment History & Audit", icon: GitCommitHorizontal },
        ].map((t) => {
          const Icon = t.icon;
          const active = tab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setTab(t.id as typeof tab)}
              className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
                active
                  ? "bg-navy-950 text-white shadow-sm"
                  : "bg-white text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {t.label}
            </button>
          );
        })}
      </div>

      {tab === "reports" ? (
        <div className="space-y-6">
          {/* Generator Card */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
              Generate Reproducible Report
            </h2>

            <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-600">Model</label>
                <select
                  value={activeModelId ?? ""}
                  onChange={(e) => onSelectModel(e.target.value || null)}
                  className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2 text-xs font-medium text-navy-900"
                >
                  {(models ?? []).map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-600">Version</label>
                <select
                  value={versionId}
                  onChange={(e) => setVersionId(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2 text-xs text-navy-900"
                >
                  <option value="">Active champion</option>
                  {(modelDetail?.versions ?? []).map((v) => (
                    <option key={v.id} value={v.id}>
                      v{v.version_number} ({v.lifecycle_status})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-600">Template</label>
                <select
                  value={templateType}
                  onChange={(e) => setTemplateType(e.target.value as typeof templateType)}
                  className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2 text-xs text-navy-900"
                >
                  {TEMPLATE_OPTIONS.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-600">
                  Detail / Source
                </label>
                <div className="flex gap-1.5">
                  <select
                    value={detailLevel}
                    onChange={(e) => setDetailLevel(e.target.value as typeof detailLevel)}
                    className="w-1/2 rounded-lg border border-slate-200 bg-slate-50 px-2 py-2 text-xs text-navy-900"
                  >
                    <option value="executive">Exec</option>
                    <option value="technical">Tech</option>
                  </select>
                  <select
                    value={sourceType}
                    onChange={(e) => setSourceType(e.target.value as typeof sourceType)}
                    className="w-1/2 rounded-lg border border-slate-200 bg-slate-50 px-2 py-2 text-xs text-navy-900"
                  >
                    <option value="all">All</option>
                    <option value="benchmark_replay">Replay</option>
                    <option value="simulated_drift">Sim</option>
                    <option value="production">Prod</option>
                  </select>
                </div>
              </div>

              <div className="lg:col-span-2">
                <label className="mb-1 block text-xs font-semibold text-slate-600">Format</label>
                <div className="flex gap-2">
                  <select
                    value={reportFormat}
                    onChange={(e) => setReportFormat(e.target.value as typeof reportFormat)}
                    className="min-w-0 flex-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2 text-xs font-medium text-navy-900"
                  >
                    <option value="html">HTML / Print-to-PDF</option>
                    <option value="json">JSON Snapshot</option>
                    <option value="csv">CSV (Formula-safe)</option>
                  </select>
                  <button
                    type="button"
                    disabled={!activeModelId || genMutation.isPending}
                    onClick={handleGenerate}
                    className="shrink-0 whitespace-nowrap rounded-lg bg-brand-600 px-4 py-2 text-xs font-semibold text-white hover:bg-brand-700 disabled:opacity-50"
                  >
                    {genMutation.isPending ? "…" : "Generate"}
                  </button>
                </div>
              </div>
            </div>

            {statusMsg ? (
              <div
                className={`mt-3 flex items-center gap-2 rounded-lg px-3 py-2 text-xs ring-1 ${
                  statusMsg.kind === "ok"
                    ? "bg-emerald-50 text-emerald-800 ring-emerald-200"
                    : "bg-red-50 text-red-700 ring-red-200"
                }`}
              >
                {statusMsg.kind === "ok" ? (
                  <CheckCircle2 className="h-4 w-4 shrink-0" />
                ) : (
                  <AlertCircle className="h-4 w-4 shrink-0" />
                )}
                <span>{statusMsg.text}</span>
              </div>
            ) : null}

              <p className="mt-3 flex items-center gap-1.5 text-[11px] text-slate-500">
              <Printer className="h-3.5 w-3.5 shrink-0" />
              HTML reports include print-ready CSS (<code className="font-mono">@media print</code>)
              — open and print to PDF in your browser. Zero raw PII rows exported.
            </p>
          </section>

          {/* Stored Reports Table */}
          <section className="min-w-0 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
              Persisted Reports ({reports?.length ?? 0})
            </h2>

            {!reports?.length ? (
              <p className="mt-4 text-xs text-slate-500">
                No reports generated yet for this scope.
              </p>
            ) : (
              <div className="mt-4 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-200 uppercase tracking-wide text-slate-500">
                    <tr>
                      <th className="py-2 pr-3 font-semibold">Report</th>
                      <th className="py-2 pr-3 font-semibold">Format</th>
                      <th className="py-2 pr-3 font-semibold">Coverage</th>
                      <th className="py-2 pr-3 font-semibold">SHA-256</th>
                      <th className="py-2 font-semibold">Download</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {reports.map((r) => (
                      <tr key={r.id} className="hover:bg-slate-50">
                        <td className="py-2.5 pr-3">
                          <p className="font-semibold text-navy-950">{r.title}</p>
                          <p className="text-[11px] text-slate-500">
                            {r.detail_level} · {r.source_type} · {fmtTime(r.created_at)}
                          </p>
                        </td>
                        <td className="py-2.5 pr-3">
                          <span className="rounded-full bg-brand-50 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase text-brand-700 ring-1 ring-brand-100">
                            {r.report_format}
                          </span>
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-slate-700">
                          <span>
                            {r.evidence_coverage?.covered_count ?? 0}/
                            {r.evidence_coverage?.total_count ?? 7}
                          </span>
                          {(r.evidence_coverage?.covered_count ?? 0) <
                          (r.evidence_coverage?.total_count ?? 7) ? (
                            <span className="ml-1.5 inline-flex rounded-full bg-amber-50 px-1.5 py-0.5 font-sans text-[10px] font-semibold text-amber-800 ring-1 ring-amber-200">
                              Incomplete
                            </span>
                          ) : null}
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-[11px] text-slate-500">
                          {r.artifact_sha256.slice(0, 12)}…
                        </td>
                        <td className="py-2.5">
                          <button
                            type="button"
                            onClick={async () => {
                              try {
                                const token = getStoredAdminToken();
                                const resp = await fetch(`${apiBase}/reports/${r.id}/download`, {
                                  headers: token ? { "X-ModelGuard-Token": token } : {},
                                });
                                if (!resp.ok) {
                                  setStatusMsg({
                                    kind: "err",
                                    text: `Download failed (HTTP ${resp.status}). Check admin token if required.`,
                                  });
                                  return;
                                }
                                const blob = await resp.blob();
                                const url = URL.createObjectURL(blob);
                                const a = document.createElement("a");
                                a.href = url;
                                a.download = `modelguard-${r.template_type}-v${r.version_number}-${r.id.slice(0, 8)}.${r.report_format}`;
                                document.body.appendChild(a);
                                a.click();
                                a.remove();
                                URL.revokeObjectURL(url);
                              } catch {
                                setStatusMsg({ kind: "err", text: "Report download failed." });
                              }
                            }}
                            className="inline-flex items-center gap-1 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-brand-700 hover:bg-brand-50"
                          >
                            <Download className="h-3 w-3" />
                            Download
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      ) : (
        <div className="grid gap-6 lg:grid-cols-12">
          {/* Chronological Deployment & Recovery Timeline */}
          <section className="min-w-0 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-7">
            <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
              Chronological Deployment &amp; Recovery Timeline
            </h2>
            <ul className="mt-4 space-y-2.5">
              {(timeline ?? []).map((evt) => (
                <li
                  key={evt.id}
                  className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-navy-950">{evt.model_name}</span>
                    <span className="font-mono text-[10px] text-slate-500">
                      {fmtTime(evt.created_at)}
                    </span>
                  </div>
                  <p className="mt-1 font-medium text-brand-800">{evt.summary}</p>
                  {evt.reason ? <p className="mt-0.5 text-slate-600">{evt.reason}</p> : null}
                  <p className="mt-1 font-mono text-[10px] text-slate-400">
                    actor={evt.actor}
                    {evt.sha256 ? ` · sha256=${evt.sha256}…` : ""}
                  </p>
                </li>
              ))}
            </ul>
          </section>

          {/* Immutable Security & Audit Log */}
          <aside className="min-w-0 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-5">
            <div className="flex items-center gap-1.5">
              <ShieldCheck className="h-4 w-4 text-brand-600" />
              <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
                Append-Only Audit Log
              </h2>
            </div>
            <ul className="mt-4 max-h-[520px] space-y-2 overflow-y-auto pr-1">
              {(auditLogs ?? []).map((a) => (
                <li key={a.id} className="rounded-lg border border-slate-100 bg-slate-50 p-2.5 text-[11px]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-navy-950">{a.action}</span>
                    <span className="font-mono text-[10px] text-slate-400">
                      {fmtTime(a.created_at)}
                    </span>
                  </div>
                  <p className="mt-0.5 text-slate-600">
                    {a.resource_type} · {a.resource_id.slice(0, 8)} · {a.actor}
                  </p>
                </li>
              ))}
            </ul>
          </aside>
        </div>
      )}
    </div>
  );
}
