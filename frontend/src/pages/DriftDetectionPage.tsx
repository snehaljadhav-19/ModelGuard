import { comparableDriftRuns } from "../lib/workflow";
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Play,
  SlidersHorizontal,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getStoredAdminToken, type FeatureDriftItem } from "../api/client";
import {
  useDriftRunDetail,
  useDriftRuns,
  useModelDetail,
  useModels,
  useRunDriftCheck,
} from "../api/hooks";

const STATUS_STYLE: Record<string, { label: string; cls: string }> = {
  no_significant_drift: {
    label: "No significant drift",
    cls: "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200",
  },
  drift_detected: {
    label: "Drift detected",
    cls: "bg-red-50 text-red-700 ring-1 ring-red-200",
  },
  insufficient_evidence: {
    label: "Insufficient evidence",
    cls: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
  },
  not_applicable: {
    label: "Not applicable",
    cls: "bg-slate-100 text-slate-600 ring-1 ring-slate-200",
  },
  pending_labels: {
    label: "Pending Labels",
    cls: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
  },
  suspected_evidence: {
    label: "Suspected evidence",
    cls: "bg-red-50 text-red-700 ring-1 ring-red-200",
  },
  no_evidence: {
    label: "No evidence",
    cls: "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200",
  },
  evaluated: {
    label: "Evaluated",
    cls: "bg-brand-50 text-brand-700 ring-1 ring-brand-100",
  },
};

function StatusBadge({ status }: { status: string }) {
  const s = STATUS_STYLE[status] ?? {
    label: status.replace(/_/g, " "),
    cls: "bg-slate-100 text-slate-700 ring-1 ring-slate-200",
  };
  return (
    <span className={`inline-flex whitespace-nowrap rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${s.cls}`}>
      {s.label}
    </span>
  );
}

function fmt(val: unknown, digits = 3): string {
  if (typeof val === "number" && Number.isFinite(val)) {
    return val.toFixed(digits);
  }
  return "—";
}

function fmtP(val: number | null): string {
  if (val === null || !Number.isFinite(val)) return "—";
  if (val < 0.001) return val.toExponential(1);
  return val.toFixed(3);
}

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";

export function DriftDetectionPage({
  selectedModelId,
  onSelectModel,
}: {
  selectedModelId: string | null;
  onSelectModel: (id: string | null) => void;
}) {
  const { data: models } = useModels();
  const effectiveModelId = selectedModelId ?? models?.[0]?.id ?? null;

  const [versionFilter, setVersionFilter] = useState("");
  const [sourceFilter, setSourceFilter] = useState<
    "all" | "production" | "benchmark_replay" | "simulated_drift"
  >("all");
  const [windowLabel, setWindowLabel] = useState<"all" | "1h" | "24h" | "7d" | "30d">("all");
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [selectedFeatureName, setSelectedFeatureName] = useState<string | null>(null);
  const [showThresholds, setShowThresholds] = useState(false);
  const [showEvidently, setShowEvidently] = useState(false);
  const [evidentlyHtml, setEvidentlyHtml] = useState<string | null>(null);
  const [evidentlyError, setEvidentlyError] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Configurable thresholds (documented defaults)
  const [psiThr, setPsiThr] = useState(0.2);
  const [alphaFdr, setAlphaFdr] = useState(0.05);
  const [minN, setMinN] = useState(30);

  useEffect(() => {
    if (!selectedModelId && models && models.length > 0) {
      onSelectModel(models[0].id);
    }
  }, [models, selectedModelId, onSelectModel]);

  useEffect(() => {
    setVersionFilter("");
    setSelectedRunId(null);
    setSelectedFeatureName(null);
    setShowEvidently(false);
  }, [effectiveModelId]);

  const { data: modelDetail } = useModelDetail(effectiveModelId);
  const { data: runs } = useDriftRuns(effectiveModelId, versionFilter || null, sourceFilter);

  const activeRunId = selectedRunId ?? runs?.[0]?.id ?? null;
  const { data: runDetail, isLoading: loadingDetail } = useDriftRunDetail(activeRunId);

  useEffect(() => {
    let cancelled = false;
    setEvidentlyHtml(null);
    setEvidentlyError(null);
    if (!showEvidently || !runDetail?.has_evidently_report) return;
    const token = getStoredAdminToken();
    fetch(`${API_BASE}/drift/runs/${runDetail.id}/evidently-html`, {
      headers: token ? { "X-ModelGuard-Token": token } : {},
    })
      .then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const text = await res.text();
        if (!cancelled) setEvidentlyHtml(text);
      })
      .catch((err) => {
        if (!cancelled)
          setEvidentlyError(
            err instanceof Error ? err.message : "Failed to load Evidently report."
          );
      });
    return () => {
      cancelled = true;
    };
  }, [showEvidently, runDetail?.id, runDetail?.has_evidently_report]);
  const runMut = useRunDriftCheck();

  const selectedFeature: FeatureDriftItem | null = useMemo(() => {
    const feats = runDetail?.features ?? [];
    if (feats.length === 0) return null;
    if (selectedFeatureName) {
      const hit = feats.find((f) => f.feature_name === selectedFeatureName);
      if (hit) return hit;
    }
    return feats[0];
  }, [runDetail, selectedFeatureName]);

  const trendData = useMemo(() => comparableDriftRuns(runs ?? [], runDetail), [runs, runDetail]);

  const handleRun = () => {
    if (!effectiveModelId) return;
    setErrorMsg(null);
    runMut.mutate(
      {
        modelId: effectiveModelId,
        payload: {
          model_version_id: versionFilter || null,
          source_type: sourceFilter,
          window_label: windowLabel,
          generate_evidently: true,
          thresholds: {
            psi_threshold: psiThr,
            alpha_fdr: alphaFdr,
            min_sample_size: minN,
          },
        },
      },
      {
        onSuccess: (detail) => {
          setSelectedRunId(detail.id);
          setSelectedFeatureName(detail.features[0]?.feature_name ?? null);
          setShowEvidently(false);
        },
        onError: (err) => {
          setErrorMsg(err instanceof Error ? err.message : "Drift check failed.");
        },
      }
    );
  };

  if (!effectiveModelId) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-600">
        No registered models found. Seed benchmarks in <strong>02 Model Registry</strong> first.
      </div>
    );
  }

  const predDrift = runDetail?.prediction_drift ?? {};
  const perfDelta = runDetail?.performance_delta ?? {};
  const concept = runDetail?.concept_drift_assessment ?? {};
  const evSummary = runDetail?.evidently_summary ?? {};

  return (
    <div className="space-y-6">
      {/* Header & Controls */}
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="font-mono text-xs font-semibold uppercase tracking-wider text-brand-600">
            Module 04 · SciPy + BH-FDR Authoritative Engine &amp; Evidently 0.7
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-navy-950">
            Drift Detection
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Compares deduplicated monitoring windows against immutable{" "}
            <code className="font-mono text-xs">train</code> feature baselines and{" "}
            <code className="font-mono text-xs">val</code> prediction baselines.
          </p>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2 text-xs">
          <select
            aria-label="Filter model version"
            value={versionFilter}
            onChange={(e) => setVersionFilter(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-medium text-navy-900"
          >
            <option value="">Active Champion</option>
            {(modelDetail?.versions ?? []).map((v) => (
              <option key={v.id} value={v.id}>
                v{v.version_number} ({v.is_active_champion ? "champion" : v.lifecycle_status})
              </option>
            ))}
          </select>

          <select
            aria-label="Select data source"
            value={sourceFilter}
            onChange={(e) =>
              setSourceFilter(
                e.target.value as "all" | "production" | "benchmark_replay" | "simulated_drift"
              )
            }
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-medium text-navy-900"
          >
            <option value="all">All Sources</option>
            <option value="production">production</option>
            <option value="benchmark_replay">benchmark_replay</option>
            <option value="simulated_drift">simulated_drift</option>
          </select>

          <select
            aria-label="Select monitoring window"
            value={windowLabel}
            onChange={(e) =>
              setWindowLabel(e.target.value as "all" | "1h" | "24h" | "7d" | "30d")
            }
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-medium text-navy-900"
          >
            <option value="all">All time</option>
            <option value="1h">Last 1h</option>
            <option value="24h">Last 24h</option>
            <option value="7d">Last 7d</option>
            <option value="30d">Last 30d</option>
          </select>

          <button
            type="button"
            onClick={() => setShowThresholds((v) => !v)}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-medium text-navy-900 hover:bg-slate-50"
            title="Configure drift thresholds"
          >
            <SlidersHorizontal className="h-3.5 w-3.5 text-brand-600" />
            Thresholds
          </button>

          <button
            type="button"
            onClick={handleRun}
            disabled={runMut.isPending}
            className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-xl bg-brand-600 px-3.5 py-1.5 font-semibold text-white shadow-sm hover:bg-brand-700 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {runMut.isPending ? "Running..." : "Run Drift Check"}
          </button>
        </div>
      </div>

      {/* Collapsible Thresholds Config */}
      {showThresholds ? (
        <div className="grid grid-cols-1 gap-3 rounded-2xl border border-brand-100 bg-brand-50/60 p-4 text-xs sm:grid-cols-3">
          <label>
            <span className="font-semibold text-navy-900">BH-FDR α (default 0.05)</span>
            <input
              type="number"
              step="0.01"
              min="0.005"
              max="0.25"
              value={alphaFdr}
              onChange={(e) => setAlphaFdr(Number(e.target.value))}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono"
            />
          </label>
          <label>
            <span className="font-semibold text-navy-900">PSI Practical Floor (default 0.20)</span>
            <input
              type="number"
              step="0.05"
              min="0.05"
              max="1.0"
              value={psiThr}
              onChange={(e) => setPsiThr(Number(e.target.value))}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono"
            />
          </label>
          <label>
            <span className="font-semibold text-navy-900">Min Sample Size (default 30)</span>
            <input
              type="number"
              min="10"
              max="500"
              value={minN}
              onChange={(e) => setMinN(Number(e.target.value))}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono"
            />
          </label>
        </div>
      ) : null}

      {errorMsg ? (
        <div className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-900">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <span>{errorMsg}</span>
        </div>
      ) : null}

      {!runDetail && !loadingDetail ? (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center">
          <TrendingUp className="mx-auto h-8 w-8 text-brand-400" />
          <h2 className="mt-3 text-base font-semibold text-navy-950">No drift checks run yet</h2>
          <p className="mx-auto mt-1 max-w-md text-xs text-slate-500">
            Drift detection requires monitoring predictions. First generate a{" "}
            <code className="font-mono">benchmark_replay</code> or{" "}
            <code className="font-mono">simulated_drift</code> batch in Live Monitoring, then run{" "}
            <strong>Run Drift Check</strong> here.
          </p>
          <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
            <Link
              to="/monitoring"
              className="inline-flex items-center gap-1.5 rounded-xl border border-brand-200 bg-brand-50 px-4 py-2 text-xs font-semibold text-brand-700 hover:bg-brand-100"
            >
              Go to Live Monitoring →
            </Link>
            <button
              type="button"
              onClick={handleRun}
              disabled={runMut.isPending}
              className="inline-flex items-center gap-1.5 rounded-xl bg-brand-600 px-4 py-2 text-xs font-semibold text-white hover:bg-brand-700"
            >
              <Play className="h-3.5 w-3.5" />
              Run First Drift Check
            </button>
          </div>
        </div>
      ) : runDetail ? (
        <>
          {/* 4-Signal Summary Row */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                1. Input Data Drift P(X)
              </p>
              <div className="mt-2">
                <StatusBadge status={runDetail.overall_status} />
              </div>
              <p className="mt-2 font-mono text-xs text-navy-900">
                {runDetail.features_drifted} / {runDetail.features_evaluated} drifted (
                {(runDetail.share_drifted_features * 100).toFixed(1)}%)
              </p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                n={runDetail.unique_sample_size} unique
                {runDetail.dedup_removed_count > 0
                  ? ` (${runDetail.dedup_removed_count} dup removed)`
                  : ""}
                {runDetail.low_sample_warning ? " · low n" : ""}
              </p>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                2. Prediction Drift P(ŷ / p)
              </p>
              <div className="mt-2">
                <StatusBadge status={String(predDrift.status ?? "insufficient_evidence")} />
              </div>
              <p className="mt-2 font-mono text-xs text-navy-900">
                PSI {fmt(predDrift.psi, 3)}
                {predDrift.wasserstein_norm != null
                  ? ` · W ${fmt(predDrift.wasserstein_norm, 3)}`
                  : predDrift.js_distance != null
                    ? ` · JS ${fmt(predDrift.js_distance, 3)}`
                    : ""}
              </p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                vs frozen val split (target: {String(predDrift.target ?? "—")})
              </p>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <p className="text-[11px] font-semibold uppercase tracking-wide text-brand-700">
                3. Performance Change
              </p>
              <div className="mt-2">
                <StatusBadge status={String(perfDelta.status ?? "pending_labels")} />
              </div>
              <p className="mt-2 font-mono text-xs text-navy-900">
                {perfDelta.status === "evaluated"
                  ? `${String(perfDelta.primary_metric)} ${fmt(perfDelta.current_value, 3)} (Δ ${
                      Number(perfDelta.delta) >= 0 ? "+" : ""
                    }${fmt(perfDelta.delta, 3)})`
                  : "Requires verified labels"}
              </p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                n={String(perfDelta.evaluated_count ?? 0)} labeled vs val baseline
              </p>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                4. Concept Drift Signal
              </p>
              <div className="mt-2">
                <StatusBadge status={String(concept.status ?? "pending_labels")} />
              </div>
              <p className="mt-2 text-[11px] leading-relaxed text-slate-600">
                {String(concept.summary ?? "Evidence-only; never conclusive proof alone.")}
              </p>
            </div>
          </div>

          {/* Reconciliation Note (if Evidently disagrees with authoritative engine) */}
          {runDetail.reconciliation_note ? (
            <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
              <span>
                <strong>Engine Reconciliation Note:</strong> {runDetail.reconciliation_note}
              </span>
            </div>
          ) : null}

          {/* Ranked Feature Table + Distribution Overlay Chart */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm xl:col-span-7">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-navy-950">
                  Ranked Feature Drift ({runDetail.features.length})
                </h2>
                <span className="font-mono text-[10px] text-slate-500">
                  source: {runDetail.source_type} · v{runDetail.version_number}
                </span>
              </div>
              <div className="mt-3 max-h-[380px] overflow-auto">
                <table className="w-full table-auto text-left text-xs">
                  <thead className="sticky top-0 bg-white">
                    <tr className="border-b border-slate-200 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                      <th className="py-2 pr-2">Feature / Test</th>
                      <th className="py-2 pr-2">Status</th>
                      <th className="py-2 pr-2">FDR q</th>
                      <th className="py-2 pr-2">PSI</th>
                      <th className="py-2 pr-2">W / JS</th>
                      <th className="py-2 text-right">Miss Δ</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {runDetail.features.map((f) => {
                      const active = selectedFeature?.feature_name === f.feature_name;
                      return (
                        <tr
                          key={f.id}
                          onClick={() => setSelectedFeatureName(f.feature_name)}
                          className={`cursor-pointer transition ${
                            active ? "bg-brand-50/80" : "hover:bg-slate-50"
                          }`}
                        >
                          <td className="py-2 pr-2 font-mono font-semibold text-navy-950">
                            {f.feature_name}
                            <span className="block font-sans text-[10px] font-normal text-slate-400">
                              {f.feature_type} · {f.test_name}
                              {f.unseen_category_rate > 0
                                ? ` · ${(f.unseen_category_rate * 100).toFixed(1)}% unseen`
                                : ""}
                            </span>
                          </td>
                          <td className="py-2 pr-2">
                            <StatusBadge status={f.status} />
                          </td>
                          <td className="whitespace-nowrap py-2 pr-2 font-mono text-[11px]">
                            {fmtP(f.fdr_q_value)}
                          </td>
                          <td className="whitespace-nowrap py-2 pr-2 font-mono text-[11px]">
                            {fmt(f.psi, 3)}
                          </td>
                          <td className="whitespace-nowrap py-2 pr-2 font-mono text-[11px]">
                            {f.feature_type === "numeric"
                              ? fmt(f.wasserstein_norm, 3)
                              : fmt(f.js_distance, 3)}
                          </td>
                          <td className="whitespace-nowrap py-2 text-right font-mono text-[11px]">
                            {(f.missing_rate_delta * 100).toFixed(1)}%
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm xl:col-span-5">
              <h2 className="text-sm font-semibold text-navy-950">
                Reference vs Current:{" "}
                <span className="font-mono text-brand-700">
                  {selectedFeature?.feature_name ?? "—"}
                </span>
              </h2>
              {selectedFeature && (selectedFeature.distribution.bins?.length ?? 0) > 0 ? (
                <div className="mt-3 h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={selectedFeature.distribution.bins}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis dataKey="bin" tick={{ fontSize: 10, fill: "#475569" }} />
                      <YAxis tick={{ fontSize: 10, fill: "#475569" }} unit="%" />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Bar dataKey="reference_pct" name="Reference (train)" fill="#1B2A4A" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="current_pct" name="Current" fill="#6D28D9" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="mt-3 flex h-56 items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50 text-xs text-slate-500">
                  Insufficient observations for histogram overlay.
                </div>
              )}

              {selectedFeature ? (
                <div className="mt-3 rounded-xl bg-slate-50 p-3 text-xs text-slate-700 ring-1 ring-slate-200">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-navy-950">Statistical Explanation</span>
                    {selectedFeature.status === "drift_detected" ? (
                      <span className="font-mono text-[10px] font-semibold uppercase text-red-700">
                        {selectedFeature.severity}
                      </span>
                    ) : (
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                    )}
                  </div>
                  <p className="mt-1 leading-relaxed">{selectedFeature.explanation}</p>
                </div>
              ) : null}
            </div>
          </div>

          {/* Historical Drift Trend + Run Selector */}
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-navy-950">
                Historical Drift Runs ({runs?.length ?? 0})
              </h2>
              <div className="flex flex-wrap gap-1.5">
                {[...(runs ?? [])]
                  .slice(0, 8)
                  .reverse()
                  .map((r, i) => (
                    <button
                      key={r.id}
                      type="button"
                      onClick={() => {
                        setSelectedRunId(r.id);
                        setShowEvidently(false);
                      }}
                      className={`rounded-lg px-2.5 py-1 font-mono text-[10px] font-semibold ${
                        r.id === runDetail.id
                          ? "bg-navy-950 text-white"
                          : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                      }`}
                    >
                      #{i + 1} · {r.source_type === "simulated_drift" ? "sim" : r.source_type === "benchmark_replay" ? "replay" : r.source_type}  · v{r.version_number} · {r.window_label} ({["no_significant_drift", "drift_detected"].includes(r.overall_status) ? `${(r.share_drifted_features * 100).toFixed(0)}%` : "N/A"})
                    </button>
                  ))}
              </div>
            </div>
            <p className="mt-2 text-xs text-slate-500">Comparable trend only: v{runDetail.version_number} · {runDetail.source_type.replace(/_/g, " ")} · {runDetail.window_label}. Different thresholds and insufficient runs are excluded.</p>
            {trendData.length >= 2 ? (
              <div className="mt-3 h-40 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={trendData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="label" tick={{ fontSize: 10, fill: "#475569" }} />
                    <YAxis tick={{ fontSize: 10, fill: "#475569" }} unit="%" />
                    <Tooltip />
                    <Line type="monotone" dataKey="drifted_pct" name="Drifted Features %" stroke="#6D28D9" strokeWidth={2} dot={{ r: 4 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : null}
          </div>

          {/* Expandable Sandboxed Evidently HTML Report Preview */}
          <div className="rounded-2xl border border-slate-200 bg-white shadow-sm">
            <button
              type="button"
              onClick={() => setShowEvidently((v) => !v)}
              className="flex w-full items-center justify-between px-5 py-4 text-left text-sm font-semibold text-navy-950 hover:bg-slate-50 rounded-2xl"
            >
              <span>
                Evidently 0.7 Diagnostic Report Preview{" "}
                <span className="ml-2 font-mono text-xs font-normal text-slate-500">
                  {evSummary.drifted_columns_count != null
                    ? `(${String(evSummary.drifted_columns_count)} cols, share ${fmt(evSummary.drifted_columns_share, 2)})`
                    : ""}
                </span>
              </span>
              {showEvidently ? (
                <ChevronUp className="h-4 w-4 text-slate-500" />
              ) : (
                <ChevronDown className="h-4 w-4 text-slate-500" />
              )}
            </button>
            {showEvidently ? (
              <div className="border-t border-slate-200 p-4">
                {runDetail.has_evidently_report ? (
                  evidentlyError ? (
                    <p className="text-xs text-red-700">
                      Failed to load Evidently preview: {evidentlyError}
                    </p>
                  ) : evidentlyHtml ? (
                    <iframe
                      title="Evidently Data Drift Report"
                      sandbox="allow-scripts"
                      referrerPolicy="no-referrer"
                      srcDoc={evidentlyHtml}
                      className="h-[540px] w-full rounded-xl border border-slate-200 bg-white"
                    />
                  ) : (
                    <p className="text-xs text-slate-500">Loading sandboxed Evidently report…</p>
                  )
                ) : (
                  <p className="text-xs text-slate-500">
                    No Evidently HTML report generated for this run (requires sample size ≥ minimum
                    threshold).
                  </p>
                )}
              </div>
            ) : null}
          </div>
        </>
      ) : null}
    </div>
  );
}
