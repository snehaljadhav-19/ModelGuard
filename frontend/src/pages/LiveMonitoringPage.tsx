import { useEffect, useState, type FormEvent } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  FlaskConical,
  List,
  Radio,
  Send,
  Tag,
  Upload,
  X,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiRequest, subscribeToEvents } from "../api/client";
import {
  useAttachLabels,
  useControlledReplay,
  useLabelRevisions,
  useModelDetail,
  useModels,
  useMonitoringSummary,
  usePredictionLogs,
  useSinglePredict,
  useUploadPredictionBatch,
} from "../api/hooks";

type ActionTab = "history" | "single" | "batch" | "simulator" | "labels";

const SOURCE_BADGE: Record<string, string> = {
  production: "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200",
  benchmark_replay: "bg-sky-50 text-sky-700 ring-1 ring-sky-200",
  simulated_drift: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
};

function fmtNum(v: unknown, digits = 3): string {
  if (typeof v === "number" && Number.isFinite(v)) {
    return v.toFixed(digits);
  }
  return "—";
}

export function LiveMonitoringPage({
  selectedModelId,
  onSelectModel,
}: {
  selectedModelId: string | null;
  onSelectModel: (id: string | null) => void;
}) {
  const qc = useQueryClient();
  const { data: models } = useModels();
  const effectiveModelId = selectedModelId ?? models?.[0]?.id ?? null;

  const [versionFilter, setVersionFilter] = useState<string>("");
  const [sourceFilter, setSourceFilter] = useState<string>("all");
  const [tab, setTab] = useState<ActionTab>("history");
  const [banner, setBanner] = useState<{ kind: "ok" | "err" | "info"; text: string } | null>(null);
  const [sseState, setSseState] = useState<"connected" | "reconnecting" | "idle">("idle");

  // Single predict state
  const [singleJson, setSingleJson] = useState("{}");
  const [singleSource, setSingleSource] = useState<"production" | "benchmark_replay">("production");

  // Batch CSV state
  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [batchSource, setBatchSource] = useState<"production" | "benchmark_replay">("production");

  // Drift simulator state
  const [simSize, setSimSize] = useState(80);
  const [simSeverity, setSimSeverity] = useState<"none" | "mild" | "moderate" | "severe">("none");
  const [simSeed, setSimSeed] = useState(42);
  const [simNumeric, setSimNumeric] = useState(true);
  const [simMissing, setSimMissing] = useState(false);
  const [simUnseen, setSimUnseen] = useState(false);
  const [simAttachLabels, setSimAttachLabels] = useState(true);

  // Label attachment state
  const [lblPredId, setLblPredId] = useState("");
  const [lblValue, setLblValue] = useState("");
  const [lblAllowCorrection, setLblAllowCorrection] = useState(false);
  const [lblReason, setLblReason] = useState("");

  useEffect(() => {
    if (!selectedModelId && models && models.length > 0) {
      onSelectModel(models[0].id);
    }
  }, [models, selectedModelId, onSelectModel]);

  useEffect(() => {
    setVersionFilter("");
  }, [effectiveModelId]);

  const { data: modelDetail } = useModelDetail(effectiveModelId);
  const { data: summary, isLoading: loadingSummary } = useMonitoringSummary(
    effectiveModelId,
    versionFilter || null,
    sourceFilter
  );
  const { data: predictions } = usePredictionLogs(
    effectiveModelId,
    versionFilter || null,
    sourceFilter
  );
  const { data: revisions } = useLabelRevisions(effectiveModelId);

  const singleMut = useSinglePredict();
  const batchMut = useUploadPredictionBatch();
  const replayMut = useControlledReplay();
  const labelMut = useAttachLabels();

  // Reconnection-safe SSE subscription with monotonic event_id deduplication
  useEffect(() => {
    if (!effectiveModelId) {
      setSseState("idle");
      return;
    }
    return subscribeToEvents(
      `/models/${effectiveModelId}/monitoring/stream`,
      (event) => {
        if (!["batch_completed", "labels_updated"].includes(event)) return;
        qc.invalidateQueries({ queryKey: ["monitoring-summary", effectiveModelId] });
        qc.invalidateQueries({ queryKey: ["monitoring-predictions", effectiveModelId] });
        qc.invalidateQueries({ queryKey: ["monitoring-label-revisions", effectiveModelId] });
        qc.invalidateQueries({ queryKey: ["overview-summary"] });
      }, setSseState,
    );
  }, [effectiveModelId, qc]);

  const handleLoadSample = async () => {
    if (!effectiveModelId) return;
    try {
      const res = await apiRequest<{ features: Record<string, unknown> }>(
        `/models/${effectiveModelId}/monitoring/sample-input`
      );
      setSingleJson(JSON.stringify(res.features, null, 2));
      setBanner({
        kind: "info",
        text: "Loaded one held-out monitoring_pool sample with target column stripped.",
      });
    } catch (err) {
      setBanner({ kind: "err", text: err instanceof Error ? err.message : "Sample fetch failed." });
    }
  };

  const handleSingleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!effectiveModelId) return;
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(singleJson) as Record<string, unknown>;
    } catch {
      setBanner({ kind: "err", text: "Single prediction input must be valid JSON." });
      return;
    }
    singleMut.mutate(
      {
        modelId: effectiveModelId,
        features: parsed,
        sourceType: singleSource,
        modelVersionId: versionFilter || null,
      },
      {
        onSuccess: (res) => {
          const p = res.prediction;
          const out =
            p.predicted_value !== null
              ? `Predicted value: ${p.predicted_value.toFixed(4)}`
              : `Predicted: ${p.predicted_label} (p=${p.predicted_proba?.toFixed(4) ?? "—"})`;
          setLblPredId(p.id);
          setBanner({
            kind: p.status === "succeeded" ? "ok" : "err",
            text:
              p.status === "succeeded"
                ? `${out} · ${p.inference_latency_ms.toFixed(2)} ms (${p.request_id})`
                : `Prediction failed: ${p.error_message}`,
          });
        },
        onError: (err) => setBanner({ kind: "err", text: err instanceof Error ? err.message : "Error" }),
      }
    );
  };

  const handleBatchSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!effectiveModelId || !batchFile) return;
    const fd = new FormData();
    fd.append("file", batchFile);
    fd.append("source_type", batchSource);
    if (versionFilter) fd.append("model_version_id", versionFilter);
    batchMut.mutate(
      { modelId: effectiveModelId, formData: fd },
      {
        onSuccess: (res) => {
          const b = res.batch;
          setBatchFile(null);
          setBanner({
            kind: "ok",
            text: `Batch processed: ${String(b.succeeded_count)} succeeded, ${String(b.failed_count)} failed (batch ${String(b.batch_processing_ms)} ms, avg inference ${String(b.avg_inference_latency_ms)} ms).`,
          });
        },
        onError: (err) => setBanner({ kind: "err", text: err instanceof Error ? err.message : "Error" }),
      }
    );
  };

  const handleReplaySubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!effectiveModelId) return;
    const shifts: Array<"numeric_shift" | "missingness_spike" | "unseen_category"> = [];
    if (simNumeric) shifts.push("numeric_shift");
    if (simMissing) shifts.push("missingness_spike");
    if (simUnseen) shifts.push("unseen_category");

    replayMut.mutate(
      {
        modelId: effectiveModelId,
        payload: {
          sample_size: Number(simSize),
          severity: simSeverity,
          shift_types: shifts,
          attach_benchmark_labels: simSeverity === "none" ? simAttachLabels : false,
          random_seed: Number(simSeed),
          model_version_id: versionFilter || null,
        },
      },
      {
        onSuccess: (res) => {
          const msg = res.labels_blocked_reason
            ? `Simulated drift batch (${res.source_type}): ${res.succeeded_count} scored. ${res.labels_blocked_reason}`
            : `Replay (${res.source_type}): ${res.succeeded_count} scored, ${res.labels_attached} verified benchmark labels attached.`;
          setBanner({ kind: res.source_type === "simulated_drift" ? "info" : "ok", text: msg });
          setTab("history");
        },
        onError: (err) => setBanner({ kind: "err", text: err instanceof Error ? err.message : "Error" }),
      }
    );
  };

  const handleLabelSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!effectiveModelId || !lblPredId.trim() || !lblValue.trim()) return;
    labelMut.mutate(
      {
        modelId: effectiveModelId,
        payload: {
          labels: [{ prediction_id: lblPredId.trim(), true_label: lblValue.trim() }],
          allow_correction: lblAllowCorrection,
          reason: lblReason.trim(),
        },
      },
      {
        onSuccess: (res) => {
          const ok = res.attached_count > 0 || res.corrected_count > 0;
          const firstErr = res.errors[0]?.reason;
          setBanner({
            kind: ok ? "ok" : "err",
            text: ok
              ? `Labels updated: ${res.attached_count} attached, ${res.corrected_count} corrected.`
              : `Rejected (${res.rejected_duplicates} dup, ${res.rejected_synthetic} synthetic): ${firstErr ?? "Invalid input"}`,
          });
          if (ok) {
            setLblValue("");
            setLblReason("");
          }
        },
        onError: (err) => setBanner({ kind: "err", text: err instanceof Error ? err.message : "Error" }),
      }
    );
  };

  if (!effectiveModelId) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-600">
        No registered models found. Seed benchmarks or train a model in <strong>02 Model Registry</strong> first.
      </div>
    );
  }

  const lp = summary?.live_performance;

  return (
    <div className="space-y-6">
      {/* Header & Controls */}
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="font-mono text-xs font-semibold uppercase tracking-wider text-brand-600">
            Module 03 · Real-Time Inference &amp; Label Lineage
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-navy-950">
            Live Monitoring
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Persistent prediction telemetry with strict separation of{" "}
            <code className="font-mono text-xs">production</code>,{" "}
            <code className="font-mono text-xs">benchmark_replay</code>, and{" "}
            <code className="font-mono text-xs">simulated_drift</code>.
          </p>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2 text-xs lg:flex-nowrap">
          <select
            aria-label="Filter model version"
            value={versionFilter}
            onChange={(e) => setVersionFilter(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-medium text-navy-900"
          >
            <option value="">All Versions</option>
            {(modelDetail?.versions ?? []).map((v) => (
              <option key={v.id} value={v.id}>
                v{v.version_number} ({v.is_active_champion ? "champion" : v.lifecycle_status})
              </option>
            ))}
          </select>

          <select
            aria-label="Filter data source"
            value={sourceFilter}
            onChange={(e) => setSourceFilter(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-medium text-navy-900"
          >
            <option value="all">All Sources</option>
            <option value="production">production</option>
            <option value="benchmark_replay">benchmark_replay</option>
            <option value="simulated_drift">simulated_drift</option>
          </select>

          <span
            className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-3 py-1 font-semibold ${
              sseState === "connected"
                ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                : "bg-amber-50 text-amber-800 ring-1 ring-amber-200"
            }`}
          >
            <Radio className="h-3.5 w-3.5" />
            {sseState === "connected" ? "Live SSE" : "Reconnecting"}
          </span>
        </div>
      </div>

      {/* Feedback Banner */}
      {banner ? (
        <div
          className={`flex items-start justify-between gap-3 rounded-xl border px-4 py-3 text-sm ${
            banner.kind === "ok"
              ? "border-emerald-200 bg-emerald-50 text-emerald-900"
              : banner.kind === "info"
                ? "border-brand-200 bg-brand-50 text-navy-900"
                : "border-red-200 bg-red-50 text-red-900"
          }`}
        >
          <span className="flex items-start gap-2">
            {banner.kind === "ok" ? (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
            ) : (
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-brand-600" />
            )}
            <span>{banner.text}</span>
          </span>
          <button type="button" onClick={() => setBanner(null)} aria-label="Dismiss">
            <X className="h-4 w-4 text-slate-500" />
          </button>
        </div>
      ) : null}

      {/* 4 KPI Strip */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            Predictions / Failures
          </p>
          <p className="mt-2 font-mono text-2xl font-semibold text-navy-950">
            {loadingSummary ? "…" : `${summary?.total_predictions ?? 0}`}
            <span className="ml-2 text-xs font-medium text-red-600">
              {summary?.prediction_failure_count ?? 0} failed (
              {summary?.prediction_failure_rate_pct ?? 0}%)
            </span>
          </p>
          <p className="mt-1 text-[11px] text-slate-500">
            System/schema failures only (separate from model error)
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            Inference Latency (p50)
          </p>
          <p className="mt-2 whitespace-nowrap font-mono text-2xl font-semibold text-navy-950">
            {fmtNum(summary?.inference_latency_ms.p50, 2)}
            <span className="ml-1 text-xs font-normal text-slate-500">ms</span>
          </p>
          <p className="mt-1 font-mono text-[11px] leading-snug text-slate-500">
            p95 {fmtNum(summary?.inference_latency_ms.p95, 2)} · p99{" "}
            {fmtNum(summary?.inference_latency_ms.p99, 2)} · batch {fmtNum(summary?.batch_processing_ms.avg, 1)} ms
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            Throughput &amp; Input Quality
          </p>
          <p className="mt-2 font-mono text-2xl font-semibold text-navy-950">
            {fmtNum(summary?.throughput_per_min, 1)}
            <span className="ml-1 text-xs font-normal text-slate-500">pred/min</span>
          </p>
          <p className="mt-1 text-[11px] text-slate-500">
            Missing: {summary?.missing_value_rows ?? 0} rows · Unseen cat:{" "}
            {summary?.unseen_category_rows ?? 0}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-brand-700">
            Verified Performance
          </p>
          {lp?.status === "evaluated" && lp.metrics ? (
            <p className="mt-2 whitespace-nowrap font-mono text-2xl font-semibold text-navy-950">
              {summary?.task_type === "regression"
                ? `MAE ${fmtNum(lp.metrics.mae, 3)}`
                : `Acc ${fmtNum(lp.metrics.accuracy, 3)}`}
            </p>
          ) : (
            <p className="mt-2 font-mono text-lg font-semibold text-amber-700">Pending Labels</p>
          )}
          <p className="mt-1 text-[11px] text-slate-500">
            {lp?.status === "evaluated" && lp.metrics
              ? `${
                  summary?.task_type === "regression"
                    ? `RMSE ${fmtNum(lp.metrics.rmse, 3)}`
                    : lp.metrics.f1 != null
                      ? `F1 ${fmtNum(lp.metrics.f1, 3)}`
                      : ""
                } · ${lp.label_coverage_pct}% (${lp.evaluated_count}/${lp.eligible_count})`
              : `Coverage: ${lp?.label_coverage_pct ?? 0}% (${lp?.evaluated_count ?? 0}/${lp?.eligible_count ?? 0} eligible)`}
          </p>
        </div>
      </div>

      {/* Charts & Data Source Row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-8">
          <h2 className="text-sm font-semibold text-navy-950">
            Prediction Distribution (
            {summary?.task_type === "regression"
              ? "Predicted Values"
              : summary?.task_type === "binary_classification"
                ? "Positive Class Probability"
                : "Predicted Classes"}
            )
          </h2>
          {summary && summary.prediction_distribution.length > 0 ? (
            <div className="mt-3 h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary.prediction_distribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="bin" tick={{ fontSize: 11, fill: "#475569" }} />
                  <YAxis tick={{ fontSize: 11, fill: "#475569" }} allowDecimals={false} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#6D28D9" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="mt-4 flex h-44 items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50 text-xs text-slate-500">
              No predictions yet for this filter. Run a Single Prediction, Batch CSV, or Controlled Replay below.
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-4">
          <h2 className="text-sm font-semibold text-navy-950">Traffic Source Breakdown</h2>
          <div className="mt-4 space-y-2.5 text-xs">
            {(
              [
                ["production", "Real API / CSV traffic (label-eligible)"],
                ["benchmark_replay", "Unmodified monitoring_pool replay"],
                ["simulated_drift", "Synthetic shift (labels blocked)"],
              ] as const
            ).map(([src, desc]) => (
              <div
                key={src}
                className="flex items-center justify-between rounded-xl border border-slate-100 bg-slate-50 px-3 py-2.5"
              >
                <div>
                  <span className={`inline-flex rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${SOURCE_BADGE[src]}`}>
                    {src}
                  </span>
                  <p className="mt-1 text-[11px] text-slate-500">{desc}</p>
                </div>
                <span className="font-mono text-base font-semibold text-navy-950">
                  {summary?.source_breakdown[src] ?? 0}
                </span>
              </div>
            ))}
          </div>
          {lp?.model_error_count != null ? (
            <p className="mt-3 text-[11px] text-slate-600">
              Model errors (vs verified labels):{" "}
              <strong className="font-mono">
                {lp.model_error_count} ({lp.model_error_rate_pct}%)
              </strong>
            </p>
          ) : null}
        </div>
      </div>

      {/* Action Tabs */}
      <div className="flex max-w-full gap-1 overflow-x-auto rounded-xl border border-slate-200 bg-white p-1 w-fit">
        {(
          [
            ["history", "History", List],
            ["single", "Single Predict", Send],
            ["batch", "Batch CSV", Upload],
            ["simulator", "Drift Simulator", FlaskConical],
            ["labels", "Ground Truth Labels", Tag],
          ] as const
        ).map(([key, label, Icon]) => (
          <button
            key={key}
            type="button"
            onClick={() => setTab(key)}
            className={`inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-2 text-xs font-semibold transition ${
              tab === key
                ? "bg-navy-950 text-white"
                : "text-slate-600 hover:bg-slate-100 hover:text-navy-950"
            }`}
          >
            <Icon className="h-3.5 w-3.5" />
            {label}
          </button>
        ))}
      </div>

      {/* Tab Content */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        {tab === "history" ? (
          (predictions?.length ?? 0) === 0 ? (
            <div className="py-8 text-center text-sm text-slate-500">
              <Activity className="mx-auto mb-2 h-6 w-6 text-slate-400" />
              No prediction logs yet. Switch to <strong>Single Predict</strong>, <strong>Batch CSV</strong>, or <strong>Drift Simulator</strong>.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[780px] text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                    <th className="py-2 pr-2">Request ID</th>
                    <th className="py-2 pr-2">Ver</th>
                    <th className="py-2 pr-2">Source</th>
                    <th className="py-2 pr-2">Prediction</th>
                    <th className="py-2 pr-2">Label</th>
                    <th className="py-2 pr-2">Latency</th>
                    <th className="py-2 pr-2">Quality</th>
                    <th className="py-2">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {(predictions ?? []).map((p) => (
                    <tr key={p.id} className="hover:bg-slate-50">
                      <td className="py-2.5 pr-2 font-mono text-[11px] text-navy-950">
                        {p.request_id}
                        <span className="block text-[10px] text-slate-400">
                          {new Date(p.created_at).toLocaleTimeString()}
                        </span>
                      </td>
                      <td className="py-2.5 pr-2 font-mono">v{p.version_number}</td>
                      <td className="py-2.5 pr-2">
                        <span className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${SOURCE_BADGE[p.source_type]}`}>
                          {p.source_type}
                        </span>
                      </td>
                      <td className="py-2.5 pr-2 font-mono text-navy-950">
                        {p.status === "failed" ? (
                          <span className="text-red-600">FAILED: {p.error_message}</span>
                        ) : p.predicted_value !== null ? (
                          p.predicted_value.toFixed(4)
                        ) : (
                          `${p.predicted_label} (p=${p.predicted_proba?.toFixed(3) ?? "—"})`
                        )}
                      </td>
                      <td className="py-2.5 pr-2 font-mono">
                        {p.true_label ? (
                          <span className="text-emerald-700">
                            {p.true_label}
                            {p.label_revision_count > 1 ? ` (r${p.label_revision_count})` : ""}
                          </span>
                        ) : p.source_type === "simulated_drift" ? (
                          <span className="text-amber-700">Blocked (sim)</span>
                        ) : (
                          <span className="text-slate-400">Pending</span>
                        )}
                      </td>
                      <td className="py-2.5 pr-2 font-mono text-slate-700">
                        {p.inference_latency_ms.toFixed(2)} ms
                      </td>
                      <td className="py-2.5 pr-2 text-[10px]">
                        {p.missing_fields.length > 0 ? (
                          <span className="mr-1 rounded bg-amber-50 px-1.5 py-0.5 text-amber-800">
                            {p.missing_fields.length} null
                          </span>
                        ) : null}
                        {Object.keys(p.unseen_categories).length > 0 ? (
                          <span className="rounded bg-red-50 px-1.5 py-0.5 text-red-700">
                            unseen cat
                          </span>
                        ) : null}
                        {p.missing_fields.length === 0 && Object.keys(p.unseen_categories).length === 0 ? (
                          <span className="text-emerald-600">OK</span>
                        ) : null}
                      </td>
                      <td className="py-2.5">
                        {p.status === "succeeded" && p.source_type !== "simulated_drift" ? (
                          <button
                            type="button"
                            onClick={() => {
                              setLblPredId(p.id);
                              setLblAllowCorrection(Boolean(p.true_label));
                              setTab("labels");
                            }}
                            className="text-[11px] font-semibold text-brand-600 hover:text-brand-700"
                          >
                            {p.true_label ? "Correct" : "Label"}
                          </button>
                        ) : (
                          <span className="text-[10px] text-slate-400">—</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        ) : null}

        {tab === "single" ? (
          <form onSubmit={handleSingleSubmit} className="space-y-4 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-slate-600">
                Target columns are automatically stripped before inference.
              </p>
              <button
                type="button"
                onClick={handleLoadSample}
                className="rounded-lg border border-brand-200 bg-brand-50 px-3 py-1.5 font-semibold text-brand-700 hover:bg-brand-100"
              >
                Load Held-Out Sample
              </button>
            </div>
            <textarea
              rows={9}
              value={singleJson}
              onChange={(e) => setSingleJson(e.target.value)}
              className="w-full rounded-xl border border-slate-300 bg-slate-50 p-3 font-mono text-xs focus:border-brand-600 focus:outline-none"
            />
            <div className="flex flex-wrap items-center gap-3">
              <select
                value={singleSource}
                onChange={(e) => setSingleSource(e.target.value as "production" | "benchmark_replay")}
                className="rounded-lg border border-slate-300 px-3 py-2"
              >
                <option value="production">source: production</option>
                <option value="benchmark_replay">source: benchmark_replay</option>
              </select>
              <button
                type="submit"
                disabled={singleMut.isPending}
                className="rounded-xl bg-brand-600 px-4 py-2 font-semibold text-white hover:bg-brand-700 disabled:opacity-50"
              >
                {singleMut.isPending ? "Scoring..." : "Run Prediction"}
              </button>
            </div>
          </form>
        ) : null}

        {tab === "batch" ? (
          <form onSubmit={handleBatchSubmit} className="max-w-lg space-y-4 text-xs">
            <p className="text-slate-600">
              Upload a CSV batch (max 20 MB). Any target column in the CSV is warned and ignored
              during scoring.
            </p>
            <input
              type="file"
              accept=".csv"
              required
              onChange={(e) => setBatchFile(e.target.files?.[0] ?? null)}
              className="w-full rounded-lg border border-slate-300 p-2"
            />
            <select
              value={batchSource}
              onChange={(e) => setBatchSource(e.target.value as "production" | "benchmark_replay")}
              className="rounded-lg border border-slate-300 px-3 py-2"
            >
              <option value="production">source: production</option>
              <option value="benchmark_replay">source: benchmark_replay</option>
            </select>
            <button
              type="submit"
              disabled={batchMut.isPending || !batchFile}
              className="block rounded-xl bg-brand-600 px-4 py-2 font-semibold text-white hover:bg-brand-700 disabled:opacity-50"
            >
              {batchMut.isPending ? "Scoring Batch..." : "Upload & Score CSV"}
            </button>
          </form>
        ) : null}

        {tab === "simulator" ? (
          <form onSubmit={handleReplaySubmit} className="space-y-4 text-xs">
            <div className="rounded-xl bg-amber-50 p-3 text-amber-900 ring-1 ring-amber-200">
              Draws strictly from the held-out <code className="font-mono">monitoring_pool</code>{" "}
              (never <code className="font-mono">locked_test</code>). Synthetic feature shifts are
              physically bounded and tagged <code className="font-mono">simulated_drift</code> —
              unchanged historical labels are automatically blocked from being recorded as verified
              outcomes.
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div>
                <label className="font-semibold text-navy-900">Severity</label>
                <select
                  value={simSeverity}
                  onChange={(e) =>
                    setSimSeverity(e.target.value as "none" | "mild" | "moderate" | "severe")
                  }
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2"
                >
                  <option value="none">none (unmodified benchmark_replay)</option>
                  <option value="mild">mild (+0.35σ)</option>
                  <option value="moderate">moderate (+0.85σ)</option>
                  <option value="severe">severe (+1.50σ)</option>
                </select>
              </div>
              <div>
                <label className="font-semibold text-navy-900">Sample Size</label>
                <input
                  type="number"
                  min={10}
                  max={500}
                  value={simSize}
                  onChange={(e) => setSimSize(Number(e.target.value))}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono"
                />
              </div>
              <div>
                <label className="font-semibold text-navy-900">Random Seed</label>
                <input
                  type="number"
                  min={0}
                  value={simSeed}
                  onChange={(e) => setSimSeed(Number(e.target.value))}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono"
                />
              </div>
            </div>

            {simSeverity !== "none" ? (
              <div className="flex flex-wrap gap-4">
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={simNumeric} onChange={(e) => setSimNumeric(e.target.checked)} />
                  Bounded numeric shift
                </label>
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={simMissing} onChange={(e) => setSimMissing(e.target.checked)} />
                  Missingness spike
                </label>
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={simUnseen} onChange={(e) => setSimUnseen(e.target.checked)} />
                  Unseen category injection
                </label>
              </div>
            ) : (
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={simAttachLabels}
                  onChange={(e) => setSimAttachLabels(e.target.checked)}
                />
                Attach verified held-out benchmark labels after scoring
              </label>
            )}

            <button
              type="submit"
              disabled={replayMut.isPending}
              className="rounded-xl bg-navy-950 px-4 py-2 font-semibold text-white hover:bg-brand-600 disabled:opacity-50"
            >
              {replayMut.isPending ? "Running Replay..." : "Run Controlled Replay"}
            </button>
          </form>
        ) : null}

        {tab === "labels" ? (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <form onSubmit={handleLabelSubmit} className="space-y-3 text-xs">
              <h3 className="text-sm font-semibold text-navy-950">Attach / Correct Ground-Truth Label</h3>
              <p className="text-slate-500">
                Duplicate labels are prevented by default. Enable auditable correction with a reason
                to revise an existing label. Simulated drift records cannot receive verified labels.
              </p>
              <div>
                <label className="font-semibold text-navy-900">Prediction ID</label>
                <input
                  type="text"
                  required
                  value={lblPredId}
                  onChange={(e) => setLblPredId(e.target.value)}
                  placeholder="Click Label/Correct in History or paste ID"
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono"
                />
              </div>
              <div>
                <label className="font-semibold text-navy-900">True Label / Value</label>
                <input
                  type="text"
                  required
                  value={lblValue}
                  onChange={(e) => setLblValue(e.target.value)}
                  placeholder="e.g. 1 / 0 (classification) or 3.45 (regression)"
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono"
                />
              </div>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={lblAllowCorrection}
                  onChange={(e) => setLblAllowCorrection(e.target.checked)}
                />
                Allow auditable correction of existing label
              </label>
              <div>
                <label className="font-semibold text-navy-900">
                  Audit Reason {lblAllowCorrection ? "(required)" : "(optional)"}
                </label>
                <input
                  type="text"
                  required={lblAllowCorrection}
                  value={lblReason}
                  onChange={(e) => setLblReason(e.target.value)}
                  placeholder="Why is this label attached or revised?"
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2"
                />
              </div>
              <button
                type="submit"
                disabled={labelMut.isPending}
                className="rounded-xl bg-brand-600 px-4 py-2 font-semibold text-white hover:bg-brand-700 disabled:opacity-50"
              >
                {labelMut.isPending ? "Saving..." : "Submit Label"}
              </button>
            </form>

            <div className="space-y-3 text-xs">
              <h3 className="text-sm font-semibold text-navy-950">
                Label Revision Audit Log ({revisions?.length ?? 0})
              </h3>
              {(revisions?.length ?? 0) === 0 ? (
                <p className="text-slate-500">No label events recorded yet.</p>
              ) : (
                <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
                  {(revisions ?? []).map((rev) => (
                    <div
                      key={rev.id}
                      className="rounded-xl border border-slate-200 bg-slate-50 p-3"
                    >
                      <div className="flex items-center justify-between">
                        <span
                          className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                            rev.action === "corrected"
                              ? "bg-amber-50 text-amber-800 ring-1 ring-amber-200"
                              : "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                          }`}
                        >
                          {rev.action}
                        </span>
                        <span className="font-mono text-[10px] text-slate-500">
                          {new Date(rev.created_at).toLocaleString()}
                        </span>
                      </div>
                      <p className="mt-1 font-mono text-[11px] text-navy-950">
                        {rev.previous_label ? `${rev.previous_label} → ` : ""}
                        {rev.new_label}
                      </p>
                      <p className="mt-0.5 text-[11px] text-slate-600">{rev.reason}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
}
