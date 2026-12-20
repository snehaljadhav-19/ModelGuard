import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  CheckCircle2,
  Info,
  Play,
  Scale,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { type LocalShapResult, type ThresholdEvalResult } from "../api/client";
import {
  useLocalShap,
  useModelDetail,
  useModels,
  usePredictionLogs,
  useReliabilityRuns,
  useRunReliability,
  useRunShap,
  useShapRuns,
  useThresholdEval,
} from "../api/hooks";

type TabKey = "reliability" | "fairness" | "shap";

function fmt(v: unknown, digits = 3): string {
  if (typeof v === "number" && Number.isFinite(v)) {
    return v.toFixed(digits);
  }
  return "—";
}

function fmtCi(ci: Array<number | null> | undefined): string {
  if (!ci || ci.length < 2 || ci[0] === null || ci[1] === null) return "—";
  return `[${ci[0].toFixed(3)}, ${ci[1].toFixed(3)}]`;
}

export function ReliabilityFairnessPage({
  selectedModelId,
  onSelectModel,
}: {
  selectedModelId: string | null;
  onSelectModel: (id: string | null) => void;
}) {
  const { data: models } = useModels();
  const effectiveModelId = selectedModelId ?? models?.[0]?.id ?? null;

  const [tab, setTab] = useState<TabKey>("reliability");
  const [versionFilter, setVersionFilter] = useState("");
  const [sourceFilter, setSourceFilter] = useState<"all" | "production" | "benchmark_replay">(
    "all"
  );
  const [selectedAttr, setSelectedAttr] = useState("");
  const [selectedPredId, setSelectedPredId] = useState("");
  const [sliderThr, setSliderThr] = useState(0.5);
  const [thrResult, setThrResult] = useState<ThresholdEvalResult | null>(null);
  const [localResult, setLocalResult] = useState<LocalShapResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedModelId && models && models.length > 0) {
      onSelectModel(models[0].id);
    }
  }, [models, selectedModelId, onSelectModel]);

  useEffect(() => {
    setVersionFilter("");
    setSelectedAttr("");
    setSelectedPredId("");
    setThrResult(null);
    setLocalResult(null);
    setErrorMsg(null);
  }, [effectiveModelId]);

  const { data: modelDetail } = useModelDetail(effectiveModelId);
  const { data: relRuns } = useReliabilityRuns(effectiveModelId, versionFilter || null);
  const { data: shapRuns } = useShapRuns(effectiveModelId, versionFilter || null);
  const { data: predLogs } = usePredictionLogs(effectiveModelId, versionFilter || null, "all");

  const relMut = useRunReliability();
  const thrMut = useThresholdEval();
  const shapMut = useRunShap();
  const localMut = useLocalShap();

  const activeRel = relRuns?.[0] ?? null;
  const activeShap = shapRuns?.[0] ?? null;

  useEffect(() => {
    if (modelDetail?.active_version?.decision_threshold != null) {
      setSliderThr(modelDetail.active_version.decision_threshold);
    }
  }, [modelDetail]);

  useEffect(() => {
    if (!selectedPredId && predLogs && predLogs.length > 0) {
      const ok = predLogs.find((p) => p.status === "succeeded");
      if (ok) setSelectedPredId(ok.id);
    }
  }, [predLogs, selectedPredId]);

  const fairAttrs = useMemo(() => {
    if (!activeRel) return [];
    const attrs = new Set(activeRel.fairness_groups.map((g) => g.sensitive_attribute));
    return Array.from(attrs);
  }, [activeRel]);

  const currentAttr = selectedAttr && fairAttrs.includes(selectedAttr) ? selectedAttr : fairAttrs[0] ?? "";
  const attrSummary =
    ((activeRel?.fairness_summary?.attributes as Record<string, Record<string, unknown>> | undefined) ??
      {})[currentAttr] ?? null;

  const attrGroups = useMemo(
    () => (activeRel?.fairness_groups ?? []).filter((g) => g.sensitive_attribute === currentAttr),
    [activeRel, currentAttr]
  );

  const baselineVsCurrentData = useMemo(() => {
    if (!activeRel || activeRel.status !== "evaluated") return [];
    if (activeRel.task_type === "regression") {
      return ["mae", "rmse", "r2"].map((k) => ({
        metric: k.toUpperCase(),
        baseline: Number(activeRel.baseline_metrics[k] ?? 0),
        current: Number(activeRel.metrics[k] ?? 0),
      }));
    }
    return ["accuracy", "precision", "recall", "f1", "roc_auc"]
      .filter((k) => activeRel.metrics[k] != null)
      .map((k) => ({
        metric: k.toUpperCase().replace("_", "-"),
        baseline: Number(activeRel.baseline_metrics[k] ?? 0),
        current: Number(activeRel.metrics[k] ?? 0),
      }));
  }, [activeRel]);

  const handleRunAudit = () => {
    if (!effectiveModelId) return;
    setErrorMsg(null);
    relMut.mutate(
      {
        modelId: effectiveModelId,
        payload: {
          model_version_id: versionFilter || null,
          source_type: sourceFilter,
          window_label: "all",
        },
      },
      { onError: (err) => setErrorMsg(err instanceof Error ? err.message : "Audit failed.") }
    );
  };

  const handleRunShap = () => {
    if (!effectiveModelId) return;
    setErrorMsg(null);
    shapMut.mutate(
      {
        modelId: effectiveModelId,
        payload: {
          model_version_id: versionFilter || null,
          source_type: sourceFilter === "all" ? "all" : sourceFilter,
          max_eval_rows: 100,
        },
      },
      { onError: (err) => setErrorMsg(err instanceof Error ? err.message : "SHAP failed.") }
    );
  };

  const handleThresholdEval = (val: number) => {
    setSliderThr(val);
    if (!effectiveModelId || modelDetail?.task_type !== "binary_classification") return;
    thrMut.mutate(
      {
        modelId: effectiveModelId,
        threshold: val,
        modelVersionId: versionFilter || null,
        sourceType: sourceFilter,
      },
      {
        onSuccess: (res) => setThrResult(res),
      }
    );
  };

  const handleExplainLocal = () => {
    if (!effectiveModelId || !selectedPredId) return;
    setErrorMsg(null);
    localMut.mutate(
      { modelId: effectiveModelId, predictionId: selectedPredId },
      {
        onSuccess: (res) => setLocalResult(res),
        onError: (err) => setErrorMsg(err instanceof Error ? err.message : "Local SHAP failed."),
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

  const diag = (activeRel?.diagnostics ?? {}) as Record<string, unknown>;
  const cm = diag.confusion_matrix as { tn: number; fp: number; fn: number; tp: number } | undefined;
  const rocCurve = (diag.roc_curve as Array<{ x: number; y: number }>) ?? [];
  const calBins = (diag.calibration_bins as Array<{ bin: string; mean_predicted: number; observed_rate: number; count: number }>) ?? [];
  const scatter = (diag.actual_vs_predicted as Array<{ actual: number; predicted: number; residual: number }>) ?? [];
  const resHist = (diag.residual_histogram as Array<{ bin: string; count: number }>) ?? [];
  const rangeErrs = (diag.error_by_prediction_range as Array<{ range: string; count: number; mae: number; residual_mean: number }>) ?? [];
  const diagWarnings = (diag.warnings as string[]) ?? [];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="font-mono text-xs font-semibold uppercase tracking-wider text-brand-600">
            Module 05 · Reliability, Fairlearn MetricFrame &amp; SHAP
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-navy-950">
            Model Reliability &amp; Fairness
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Verified-label performance diagnostics, subgroup fairness audits, and model-agnostic
            SHAP explanations.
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
            aria-label="Filter monitoring source"
            value={sourceFilter}
            onChange={(e) =>
              setSourceFilter(e.target.value as "all" | "production" | "benchmark_replay")
            }
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-medium text-navy-900"
          >
            <option value="all">Eligible (prod + replay)</option>
            <option value="production">production</option>
            <option value="benchmark_replay">benchmark_replay</option>
          </select>

          <button
            type="button"
            onClick={handleRunAudit}
            disabled={relMut.isPending}
            className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-xl bg-brand-600 px-3.5 py-1.5 font-semibold text-white hover:bg-brand-700 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {relMut.isPending ? "Auditing..." : "Run Audit"}
          </button>

          <button
            type="button"
            onClick={handleRunShap}
            disabled={shapMut.isPending}
            className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-xl bg-navy-950 px-3.5 py-1.5 font-semibold text-white hover:bg-brand-600 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {shapMut.isPending ? "Computing..." : "Run SHAP"}
          </button>
        </div>
      </div>

      {errorMsg ? (
        <div className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-900">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <span>{errorMsg}</span>
        </div>
      ) : null}

      {/* 3 Connected Tabs */}
      <div className="flex max-w-full flex-wrap gap-1 rounded-xl border border-slate-200 bg-white p-1 w-fit">
        {(
          [
            ["reliability", "Model Reliability", ShieldCheck],
            ["fairness", "Fairness Analysis", Scale],
            ["shap", "Explainable AI", Sparkles],
          ] as const
        ).map(([key, label, Icon]) => (
          <button
            key={key}
            type="button"
            onClick={() => setTab(key)}
            className={`inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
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

      {/* TAB 1: MODEL RELIABILITY */}
      {tab === "reliability" ? (
        !activeRel ? (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-600">
            <p>
              No reliability audit run yet for this model. Ensure non-synthetic predictions with
              verified ground-truth labels exist in Live Monitoring, then click{" "}
              <strong>Run Audit</strong>.
            </p>
            <div className="mt-4 flex justify-center gap-2">
              <Link
                to="/monitoring"
                className="inline-flex items-center gap-1.5 rounded-xl border border-brand-200 bg-brand-50 px-4 py-2 text-xs font-semibold text-brand-700 hover:bg-brand-100"
              >
                Go to Live Monitoring →
              </Link>
            </div>
          </div>
        ) : activeRel.status === "pending_labels" ? (
          <div className="flex flex-col gap-3 rounded-2xl border border-amber-200 bg-amber-50 p-6 text-sm text-amber-900 sm:flex-row sm:items-center sm:justify-between">
            <span>
              <strong>Pending Labels:</strong> No verified non-synthetic labels available in this
              window (`0/{activeRel.eligible_count}` eligible). Performance metrics are intentionally
              withheld.
            </span>
            <Link
              to="/monitoring"
              className="inline-flex shrink-0 items-center rounded-xl bg-amber-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-amber-800"
            >
              Attach Labels →
            </Link>
          </div>
        ) : (
          <div className="space-y-6">
            {diagWarnings.length > 0 ? (
              <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                <span>{diagWarnings.join(" ")}</span>
              </div>
            ) : null}

            {/* Baseline vs Current Chart + CI Table */}
            <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm xl:col-span-6">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-navy-950">
                    Validation Baseline vs Current ({activeRel.source_type})
                  </h2>
                  <span className="font-mono text-[11px] text-slate-500">
                    n={activeRel.evaluated_count} ({activeRel.label_coverage_pct}% cov.)
                  </span>
                </div>
                <div className="mt-3 h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={baselineVsCurrentData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis dataKey="metric" tick={{ fontSize: 11, fill: "#475569" }} />
                      <YAxis tick={{ fontSize: 11, fill: "#475569" }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Bar dataKey="baseline" name="Val Baseline" fill="#1B2A4A" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="current" name="Current Window" fill="#6D28D9" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm xl:col-span-6">
                <h2 className="text-sm font-semibold text-navy-950">
                  Evaluated Metrics &amp; 95% Confidence Intervals
                </h2>
                <div className="mt-3 overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                        <th className="py-2 pr-2">Metric</th>
                        <th className="py-2 pr-2">Current</th>
                        <th className="py-2 pr-2">95% CI</th>
                        <th className="py-2">Val Baseline</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono">
                      {Object.entries(activeRel.metrics).map(([k, v]) => (
                        <tr key={k}>
                          <td className="py-2 pr-2 font-sans font-medium text-navy-950">
                            {k.replace(/_/g, " ")}
                          </td>
                          <td className="py-2 pr-2 font-semibold text-navy-950">{fmt(v, 4)}</td>
                          <td className="py-2 pr-2 text-slate-500">
                            {fmtCi(activeRel.confidence_intervals[k])}
                          </td>
                          <td className="py-2 text-slate-600">
                            {fmt(activeRel.baseline_metrics[k], 4)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>

            {/* Task-Adaptive Deep Diagnostics */}
            {activeRel.task_type === "binary_classification" ? (
              <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
                {/* ROC Curve */}
                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <h3 className="text-sm font-semibold text-navy-950">ROC Curve</h3>
                  {rocCurve.length > 0 ? (
                    <div className="mt-3 h-48 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={rocCurve}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                          <XAxis dataKey="x" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} />
                          <YAxis dataKey="y" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} />
                          <Tooltip />
                          <Line type="monotone" dataKey="y" name="TPR" stroke="#6D28D9" strokeWidth={2} dot={false} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <p className="mt-4 text-xs text-slate-500">Undefined (single class).</p>
                  )}
                </div>

                {/* Calibration Curve */}
                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <h3 className="text-sm font-semibold text-navy-950">Calibration Curve (ECE {fmt(activeRel.metrics.ece, 3)})</h3>
                  <div className="mt-3 h-48 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={calBins}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                        <XAxis dataKey="bin" tick={{ fontSize: 9 }} />
                        <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                        <Tooltip />
                        <Line type="monotone" dataKey="mean_predicted" name="Mean Pred" stroke="#1B2A4A" strokeWidth={2} />
                        <Line type="monotone" dataKey="observed_rate" name="Observed" stroke="#6D28D9" strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Confusion Matrix + Exploratory Threshold */}
                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <h3 className="text-sm font-semibold text-navy-950">Confusion &amp; Threshold Explorer</h3>
                  {cm ? (
                    <div className="mt-3 grid grid-cols-2 gap-2 text-center font-mono text-xs">
                      <div className="rounded-lg bg-slate-50 p-2 ring-1 ring-slate-200">
                        TN: <strong>{(thrResult?.confusion_matrix ?? cm).tn}</strong>
                      </div>
                      <div className="rounded-lg bg-amber-50 p-2 ring-1 ring-amber-200">
                        FP: <strong>{(thrResult?.confusion_matrix ?? cm).fp}</strong>
                      </div>
                      <div className="rounded-lg bg-amber-50 p-2 ring-1 ring-amber-200">
                        FN: <strong>{(thrResult?.confusion_matrix ?? cm).fn}</strong>
                      </div>
                      <div className="rounded-lg bg-emerald-50 p-2 ring-1 ring-emerald-200">
                        TP: <strong>{(thrResult?.confusion_matrix ?? cm).tp}</strong>
                      </div>
                    </div>
                  ) : null}

                  <div className="mt-4 text-xs">
                    <div className="flex justify-between">
                      <span className="font-semibold text-navy-900">Exploratory Threshold</span>
                      <span className="font-mono font-semibold text-brand-700">
                        {sliderThr.toFixed(2)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min="0.05"
                      max="0.95"
                      step="0.01"
                      value={sliderThr}
                      onChange={(e) => handleThresholdEval(Number(e.target.value))}
                      className="mt-1 w-full accent-brand-600"
                    />
                    {thrResult ? (
                      <p className="mt-1 font-mono text-[11px] text-navy-900">
                        P {fmt(thrResult.precision, 3)} · R {fmt(thrResult.recall, 3)} · F1{" "}
                        {fmt(thrResult.f1, 3)}
                      </p>
                    ) : null}
                    <p className="mt-1 text-[10px] text-slate-500">
                      Exploratory only — does not alter production champion threshold.
                    </p>
                  </div>
                </div>
              </div>
            ) : activeRel.task_type === "regression" ? (
              <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <h3 className="text-sm font-semibold text-navy-950">Actual vs Predicted</h3>
                  <div className="mt-3 h-48 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                        <XAxis dataKey="actual" name="Actual" type="number" tick={{ fontSize: 10 }} />
                        <YAxis dataKey="predicted" name="Predicted" type="number" tick={{ fontSize: 10 }} />
                        <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                        <Scatter data={scatter} fill="#6D28D9" />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <h3 className="text-sm font-semibold text-navy-950">Residual Distribution</h3>
                  <div className="mt-3 h-48 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={resHist}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                        <XAxis dataKey="bin" tick={{ fontSize: 9 }} />
                        <YAxis tick={{ fontSize: 10 }} allowDecimals={false} />
                        <Tooltip />
                        <Bar dataKey="count" fill="#1B2A4A" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <h3 className="text-sm font-semibold text-navy-950">Error by Prediction Range</h3>
                  <div className="mt-3 space-y-2 text-xs">
                    {rangeErrs.map((row) => (
                      <div
                        key={row.range}
                        className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2 font-mono ring-1 ring-slate-200"
                      >
                        <span className="text-navy-900">{row.range}</span>
                        <span className="text-slate-600">
                          MAE {row.mae.toFixed(3)} · n={row.count}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ) : null}
          </div>
        )
      ) : null}

      {/* TAB 2: FAIRNESS ANALYSIS */}
      {tab === "fairness" ? (
        !activeRel ? (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-600">
            Click <strong>Run Audit</strong> to compute Fairlearn subgroup fairness metrics.
          </div>
        ) : activeRel.fairness_status === "not_applicable" ? (
          <div className="rounded-2xl border border-slate-200 bg-white p-8 shadow-sm">
            <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-700">
              Not Applicable
            </span>
            <h2 className="mt-3 text-lg font-semibold text-navy-950">
              Fairness audit not applicable for this model
            </h2>
            <p className="mt-1 text-sm text-slate-600">
              {String(
                activeRel.fairness_summary.reason ??
                  "No protected group attributes are defined for this dataset."
              )}
            </p>
          </div>
        ) : (
          <div className="space-y-5">
            <div className="flex items-start gap-2 rounded-xl border border-brand-200 bg-brand-50 px-4 py-3 text-xs text-navy-900">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-brand-600" />
              <span>
                {String(
                  activeRel.fairness_summary.caveat ??
                    "Statistical disparities alone do not prove discrimination. No universal pass/fail score is assigned."
                )}
              </span>
            </div>

            {fairAttrs.length > 0 ? (
              <>
                <div className="flex flex-wrap items-center gap-2">
                  {fairAttrs.map((attr) => (
                    <button
                      key={attr}
                      type="button"
                      onClick={() => setSelectedAttr(attr)}
                      className={`rounded-lg px-3 py-1.5 font-mono text-xs font-semibold ${
                        currentAttr === attr
                          ? "bg-navy-950 text-white"
                          : "border border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                      }`}
                    >
                      {attr}
                    </button>
                  ))}
                </div>

                {activeRel.fairness_status === "partially_evaluated" && (
                  <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
                    Partial evidence: some protected groups or outcome samples are insufficient. Displayed disparities cover eligible groups only.
                  </div>
                )}
                {["evaluated", "partially_evaluated"].includes(String(attrSummary?.status)) && attrSummary ? (
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    <div className="rounded-xl border border-slate-200 bg-white p-4">
                      <p className="text-[10px] font-semibold uppercase text-slate-500">
                        Demographic Parity Diff
                      </p>
                      <p className="mt-1 font-mono text-xl font-semibold text-navy-950">
                        {fmt(attrSummary.demographic_parity_difference, 4)}
                      </p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-4">
                      <p className="text-[10px] font-semibold uppercase text-slate-500">
                        Equal Opportunity Diff (TPR)
                      </p>
                      <p className="mt-1 font-mono text-xl font-semibold text-navy-950">
                        {fmt(attrSummary.equal_opportunity_difference, 4)}
                      </p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-4">
                      <p className="text-[10px] font-semibold uppercase text-slate-500">
                        Equalized Odds Diff
                      </p>
                      <p className="mt-1 font-mono text-xl font-semibold text-navy-950">
                        {fmt(attrSummary.equalized_odds_difference, 4)}
                      </p>
                    </div>
                  </div>
                ) : attrSummary?.reason ? (
                  <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
                    <strong>Insufficient Evidence:</strong> {String(attrSummary.reason)}
                  </div>
                ) : null}

                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <h3 className="text-sm font-semibold text-navy-950">
                    Subgroup Metrics (Fairlearn MetricFrame · <code className="font-mono">{currentAttr}</code>)
                  </h3>
                  <div className="mt-3 overflow-x-auto">
                    <table className="w-full min-w-[640px] text-left text-xs">
                      <thead>
                        <tr className="border-b border-slate-200 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                          <th className="py-2 pr-2">Group</th>
                          <th className="py-2 pr-2">Sample n</th>
                          <th className="py-2 pr-2">Selection Rate (95% CI)</th>
                          <th className="py-2 pr-2">Accuracy</th>
                          <th className="py-2 pr-2">TPR</th>
                          <th className="py-2 pr-2">FPR</th>
                          <th className="py-2">FNR</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono">
                        {attrGroups.map((g) => (
                          <tr key={g.id}>
                            <td className="py-2.5 pr-2 font-sans font-semibold text-navy-950">
                              {g.group_value}
                              {g.low_sample_warning ? (
                                <span className="ml-1.5 rounded bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-800 ring-1 ring-amber-200">
                                  low n
                                </span>
                              ) : null}
                            </td>
                            <td className="py-2.5 pr-2">{g.group_size}</td>
                            <td className="py-2.5 pr-2">
                              {fmt(g.metrics.selection_rate, 3)}{" "}
                              <span className="text-[10px] text-slate-400">
                                {fmtCi(g.confidence_intervals.selection_rate)}
                              </span>
                            </td>
                            <td className="py-2.5 pr-2">{fmt(g.metrics.accuracy, 3)}</td>
                            <td className="py-2.5 pr-2">{fmt(g.metrics.tpr, 3)}</td>
                            <td className="py-2.5 pr-2">{fmt(g.metrics.fpr, 3)}</td>
                            <td className="py-2.5">{fmt(g.metrics.fnr, 3)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            ) : (
              <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900">
                {String(activeRel.fairness_summary.reason ?? "Insufficient subgroup samples.")}
              </div>
            )}
          </div>
        )
      ) : null}

      {/* TAB 3: EXPLAINABLE AI (SHAP) */}
      {tab === "shap" ? (
        <div className="space-y-6">
          {!activeShap ? (
            <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-600">
              No SHAP run computed yet. Click <strong>Run SHAP</strong> above to compute baseline vs
              current global feature importance and verify additivity.
            </div>
          ) : (
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-navy-950">
                    Global Feature Importance (Mapped to Original Features)
                  </h2>
                  <p className="text-xs text-slate-500">
                    {activeShap.notes}
                  </p>
                </div>
                <div className="flex flex-wrap gap-2 font-mono text-[11px]">
                  <span className="rounded-full bg-navy-950 px-2.5 py-0.5 text-white">
                    {activeShap.explainer_type} · {activeShap.output_scale}
                  </span>
                  <span
                    className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-semibold ${
                      activeShap.additivity_passed
                        ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                        : "bg-red-50 text-red-700 ring-1 ring-red-200"
                    }`}
                  >
                    <CheckCircle2 className="h-3 w-3" />
                    Additivity err {activeShap.additivity_max_error?.toExponential(1) ?? "—"}
                  </span>
                  <span className="rounded-full bg-brand-50 px-2.5 py-0.5 font-semibold text-brand-700 ring-1 ring-brand-100">
                    Spearman ρ {fmt(activeShap.spearman_rank_corr, 3)}
                  </span>
                </div>
              </div>

              <div className="mt-4 h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={activeShap.global_importance.slice(0, 10)}
                    layout="vertical"
                    margin={{ left: 30, right: 20 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis type="number" tick={{ fontSize: 10 }} />
                    <YAxis
                      type="category"
                      dataKey="feature"
                      width={110}
                      interval={0}
                      tick={{ fontSize: 11, fill: "#0B1221" }}
                    />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Bar
                      dataKey="baseline_mean_abs_shap"
                      name="Baseline (val)"
                      fill="#1B2A4A"
                      radius={[0, 4, 4, 0]}
                    />
                    <Bar
                      dataKey="current_mean_abs_shap"
                      name="Current"
                      fill="#6D28D9"
                      radius={[0, 4, 4, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* Local Contribution Inspector */}
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-navy-950">
                  Local Prediction Explanation (SHAP contributions)
                </h2>
                <p className="text-xs text-slate-500">
                  Select a logged prediction to inspect positive and negative feature contributions.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <select
                  aria-label="Select prediction to explain"
                  value={selectedPredId}
                  onChange={(e) => setSelectedPredId(e.target.value)}
                  className="max-w-xs rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 font-mono text-[11px]"
                >
                  {(predLogs ?? [])
                    .filter((p) => p.status === "succeeded")
                    .slice(0, 20)
                    .map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.request_id} ·{" "}
                        {p.predicted_value !== null
                          ? p.predicted_value.toFixed(3)
                          : `${p.predicted_label} (p=${p.predicted_proba?.toFixed(2)})`}
                      </option>
                    ))}
                </select>
                <button
                  type="button"
                  onClick={handleExplainLocal}
                  disabled={!selectedPredId || localMut.isPending}
                  className="rounded-xl bg-brand-600 px-3.5 py-1.5 font-semibold text-white hover:bg-brand-700 disabled:opacity-50"
                >
                  {localMut.isPending ? "Explaining..." : "Explain Prediction"}
                </button>
              </div>
            </div>

            {localResult ? (
              <div className="mt-4 space-y-3">
                <div className="flex flex-wrap gap-3 font-mono text-xs text-navy-900">
                  <span>
                    Base: <strong>{localResult.base_value.toFixed(4)}</strong>
                  </span>
                  <span>
                    Output ({localResult.output_scale}):{" "}
                    <strong className="text-brand-700">{localResult.model_output.toFixed(4)}</strong>
                  </span>
                  <span className={localResult.additivity_passed ? "text-emerald-700" : "text-red-700"}>
                    Additivity err: {localResult.additivity_error.toExponential(1)}
                  </span>
                </div>

                <div className="h-80 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={localResult.contributions}
                      layout="vertical"
                      margin={{ left: 30, right: 20 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis type="number" tick={{ fontSize: 10 }} />
                      <YAxis
                        type="category"
                        dataKey="feature"
                        width={110}
                        interval={0}
                        tick={{ fontSize: 11, fill: "#0B1221" }}
                      />
                      <ReferenceLine x={0} stroke="#64748B" />
                      <Tooltip />
                      <Bar dataKey="shap_value" name="SHAP Contribution" radius={[4, 4, 4, 4]}>
                        {localResult.contributions.map((entry) => (
                          <Cell
                            key={entry.feature}
                            fill={entry.shap_value >= 0 ? "#6D28D9" : "#1B2A4A"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="text-[11px] text-slate-500">{localResult.disclaimer}</p>
              </div>
            ) : null}
          </div>
        </div>
      ) : null}
    </div>
  );
}
