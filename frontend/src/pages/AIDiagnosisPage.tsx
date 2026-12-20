import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  GitBranch,
  HelpCircle,
  Info,
  Play,
  Send,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import {
  type DiagnosisItem,
  type DiagnosisQAResult,
  type RecommendationItem,
} from "../api/client";
import {
  useAskDiagnosis,
  useDiagnoses,
  useModelDetail,
  useModels,
  useRunDiagnosis,
  useUpdateRecommendation,
} from "../api/hooks";

interface AIDiagnosisPageProps {
  selectedModelId: string | null;
  onSelectModel: (id: string | null) => void;
}

const OVERALL_STYLE: Record<string, { label: string; cls: string; border: string }> = {
  healthy: {
    label: "Healthy",
    cls: "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200",
    border: "border-emerald-200",
  },
  monitor: {
    label: "Monitor",
    cls: "bg-sky-50 text-sky-700 ring-1 ring-sky-200",
    border: "border-sky-200",
  },
  investigation_required: {
    label: "Investigation required",
    cls: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
    border: "border-amber-200",
  },
  action_required: {
    label: "Action required",
    cls: "bg-red-50 text-red-700 ring-1 ring-red-200",
    border: "border-red-200",
  },
  insufficient_evidence: {
    label: "Insufficient Evidence — Monitoring Required",
    cls: "bg-slate-100 text-slate-800 ring-1 ring-slate-300",
    border: "border-slate-300",
  },
};

const SEVERITY_STYLE: Record<string, string> = {
  high: "bg-red-50 text-red-700 ring-1 ring-red-200",
  moderate: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
  mild: "bg-sky-50 text-sky-700 ring-1 ring-sky-200",
  low: "bg-slate-100 text-slate-600 ring-1 ring-slate-200",
};

const REC_STATUS_OPTIONS: Array<{ value: RecommendationItem["status"]; label: string }> = [
  { value: "new", label: "New" },
  { value: "needs_investigation", label: "Needs investigation" },
  { value: "ready_for_action", label: "Ready for action" },
  { value: "deferred", label: "Deferred" },
  { value: "resolved", label: "Resolved" },
];

const ROUTE_LABEL: Record<string, string> = {
  "/monitoring": "Live Monitoring",
  "/drift": "Drift Detection",
  "/reliability": "Reliability & Fairness",
  "/retraining": "Model Recovery",
  "/registry": "Model Registry",
};

const MODE_META: Record<
  DiagnosisItem["source_mode"],
  { label: string; cls: string }
> = {
  deterministic_only: {
    label: "Deterministic mode",
    cls: "bg-slate-100 text-slate-700 ring-1 ring-slate-200",
  },
  gemini_assisted: {
    label: "Gemini assisted",
    cls: "bg-brand-50 text-brand-700 ring-1 ring-brand-200",
  },
  gemini_fallback: {
    label: "Gemini fallback",
    cls: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
  },
};

const QUICK_QUESTIONS = [
  "Should we retrain right now?",
  "Are there fairness concerns?",
  "What could be causing these signals?",
];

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

export function AIDiagnosisPage({ selectedModelId, onSelectModel }: AIDiagnosisPageProps) {
  const { data: models } = useModels();
  const activeModelId = selectedModelId ?? models?.[0]?.id ?? null;

  useEffect(() => {
    if (!selectedModelId && models?.[0]?.id) {
      onSelectModel(models[0].id);
    }
  }, [selectedModelId, models, onSelectModel]);

  const { data: modelDetail } = useModelDetail(activeModelId);
  const { data: diagnoses, isLoading } = useDiagnoses(activeModelId);
  const runMutation = useRunDiagnosis();
  const updateRecMutation = useUpdateRecommendation();
  const askMutation = useAskDiagnosis();

  const [versionId, setVersionId] = useState<string>("");
  const [sourceType, setSourceType] = useState<
    "all" | "production" | "benchmark_replay" | "simulated_drift"
  >("all");
  const [windowLabel, setWindowLabel] = useState<"all" | "1h" | "24h" | "7d" | "30d">("all");
  const [selectedDiagId, setSelectedDiagId] = useState<string | null>(null);
  const [recDrafts, setRecDrafts] = useState<
    Record<string, { status: RecommendationItem["status"]; note: string }>
  >({});
  const [recErrors, setRecErrors] = useState<Record<string, string>>({});
  const [recSaved, setRecSaved] = useState<string | null>(null);
  const [question, setQuestion] = useState("");
  const [qaResult, setQaResult] = useState<DiagnosisQAResult | null>(null);

  useEffect(() => {
    setVersionId("");
    setSelectedDiagId(null);
    setQaResult(null);
    setRecErrors({});
    setRecSaved(null);
  }, [activeModelId]);

  const orderedDiagnoses = useMemo(() => {
    if (!diagnoses) return [];
    return [...diagnoses].reverse();
  }, [diagnoses]);

  const currentDiag: DiagnosisItem | null = useMemo(() => {
    if (!diagnoses?.length) return null;
    if (selectedDiagId) {
      const found = diagnoses.find((d) => d.id === selectedDiagId);
      if (found) return found;
    }
    return diagnoses[0];
  }, [diagnoses, selectedDiagId]);

  useEffect(() => {
    setQaResult(null);
    setRecErrors({});
    setRecSaved(null);
    if (!currentDiag) {
      setRecDrafts({});
      return;
    }
    const next: Record<string, { status: RecommendationItem["status"]; note: string }> = {};
    for (const r of currentDiag.recommendations) {
      next[r.id] = { status: r.status, note: r.verification_note };
    }
    setRecDrafts(next);
  }, [currentDiag?.id]);

  const handleRunDiagnosis = () => {
    if (!activeModelId) return;
    runMutation.mutate(
      {
        modelId: activeModelId,
        payload: {
          model_version_id: versionId || null,
          source_type: sourceType,
          window_label: windowLabel,
          use_gemini: true,
        },
      },
      {
        onSuccess: (diag) => {
          setSelectedDiagId(diag.id);
        },
      }
    );
  };

  const handleSaveRec = (rec: RecommendationItem) => {
    if (!activeModelId) return;
    const draft = recDrafts[rec.id] ?? { status: rec.status, note: rec.verification_note };
    if (draft.status === "resolved" && draft.note.trim().length < 5) {
      setRecErrors((prev) => ({
        ...prev,
        [rec.id]: "Add a verification note (5+ chars) before marking resolved.",
      }));
      return;
    }
    setRecErrors((prev) => {
      const next = { ...prev };
      delete next[rec.id];
      return next;
    });
    updateRecMutation.mutate(
      {
        modelId: activeModelId,
        recommendationId: rec.id,
        status: draft.status,
        verificationNote: draft.note,
      },
      {
        onSuccess: () => {
          setRecSaved(rec.id);
          setTimeout(() => setRecSaved((curr) => (curr === rec.id ? null : curr)), 2500);
        },
        onError: (err) => {
          setRecErrors((prev) => ({
            ...prev,
            [rec.id]: err instanceof Error ? err.message : "Failed to update recommendation.",
          }));
        },
      }
    );
  };

  const handleAsk = (qText?: string) => {
    const q = (qText ?? question).trim();
    if (!currentDiag || q.length < 3) return;
    setQuestion(q);
    askMutation.mutate(
      { diagnosisId: currentDiag.id, question: q },
      { onSuccess: (res) => setQaResult(res) }
    );
  };

  const overallMeta = currentDiag
    ? OVERALL_STYLE[currentDiag.overall_status] ?? OVERALL_STYLE.monitor
    : OVERALL_STYLE.insufficient_evidence;
  const modeMeta = currentDiag ? MODE_META[currentDiag.source_mode] : MODE_META.deterministic_only;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-brand-600/10 text-brand-700">
              <Sparkles className="h-4 w-4" />
            </span>
            <h1 className="text-2xl font-bold tracking-tight text-navy-950">
              AI Diagnosis &amp; Recommendations
            </h1>
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Evidence-linked diagnosis across monitoring, drift, reliability, fairness, and SHAP.
            Retraining is never triggered solely by data drift.
          </p>
        </div>

        <span
          className={`inline-flex w-fit items-center gap-1.5 whitespace-nowrap rounded-full px-3 py-1 text-xs font-semibold ${modeMeta.cls}`}
        >
          <span className="h-1.5 w-1.5 rounded-full bg-current opacity-70" />
          {modeMeta.label}
          {currentDiag?.llm_model ? ` · ${currentDiag.llm_model}` : ""}
        </span>
      </div>

      {/* Controls Bar */}
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:flex-nowrap">
          <div className="min-w-0 flex-1">
            <label className="mb-1 block text-xs font-semibold text-slate-600">Model</label>
            <select
              value={activeModelId ?? ""}
              onChange={(e) => onSelectModel(e.target.value || null)}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm font-medium text-navy-900 focus:border-brand-600 focus:outline-none focus:ring-2 focus:ring-brand-100"
            >
              {(models ?? []).map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.task_type === "regression" ? "Regression" : "Classification"})
                </option>
              ))}
            </select>
          </div>

          <div className="w-full lg:w-36">
            <label className="mb-1 block text-xs font-semibold text-slate-600">Version</label>
            <select
              value={versionId}
              onChange={(e) => setVersionId(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-navy-900 focus:border-brand-600 focus:outline-none focus:ring-2 focus:ring-brand-100"
            >
              <option value="">Active champion</option>
              {(modelDetail?.versions ?? []).map((v) => (
                <option key={v.id} value={v.id}>
                  v{v.version_number} {v.is_active_champion ? "(Champion)" : ""}
                </option>
              ))}
            </select>
          </div>

          <div className="w-full lg:w-44">
            <label className="mb-1 block text-xs font-semibold text-slate-600">Traffic Source</label>
            <select
              value={sourceType}
              onChange={(e) => setSourceType(e.target.value as typeof sourceType)}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-navy-900 focus:border-brand-600 focus:outline-none focus:ring-2 focus:ring-brand-100"
            >
              <option value="all">All sources</option>
              <option value="production">Production</option>
              <option value="benchmark_replay">Benchmark replay</option>
              <option value="simulated_drift">Simulated drift</option>
            </select>
          </div>

          <div className="w-full lg:w-32">
            <label className="mb-1 block text-xs font-semibold text-slate-600">Window</label>
            <select
              value={windowLabel}
              onChange={(e) => setWindowLabel(e.target.value as typeof windowLabel)}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-navy-900 focus:border-brand-600 focus:outline-none focus:ring-2 focus:ring-brand-100"
            >
              <option value="all">All time</option>
              <option value="1h">Last 1h</option>
              <option value="24h">Last 24h</option>
              <option value="7d">Last 7d</option>
              <option value="30d">Last 30d</option>
            </select>
          </div>

          <button
            type="button"
            onClick={handleRunDiagnosis}
            disabled={!activeModelId || runMutation.isPending}
            className="inline-flex shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-lg bg-brand-600 px-4 py-2 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Play className="h-4 w-4" />
            {runMutation.isPending ? "Running..." : "Run Diagnosis"}
          </button>
        </div>

        {runMutation.isError ? (
          <div className="mt-3 flex items-center gap-2 rounded-lg bg-red-50 px-3 py-2 text-xs text-red-700 ring-1 ring-red-200">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>
              {runMutation.error instanceof Error
                ? runMutation.error.message
                : "Failed to run diagnosis."}
            </span>
          </div>
        ) : null}

        {orderedDiagnoses.length > 1 ? (
          <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3">
            <span className="text-xs font-semibold text-slate-500">History:</span>
            {orderedDiagnoses.map((d, idx) => {
              const active = d.id === currentDiag?.id;
              return (
                <button
                  key={d.id}
                  type="button"
                  onClick={() => setSelectedDiagId(d.id)}
                  className={`whitespace-nowrap rounded-full px-2.5 py-1 text-xs font-medium transition-colors ${
                    active
                      ? "bg-navy-900 text-white"
                      : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                  }`}
                >
                  #{idx + 1} · {d.source_type.replace(/_/g, " ")} · v{d.version_number}
                </button>
              );
            })}
          </div>
        ) : null}
      </div>

      {/* Empty / Loading */}
      {isLoading ? (
        <div className="rounded-2xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
          Loading persisted diagnoses...
        </div>
      ) : !currentDiag ? (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center">
          <Sparkles className="mx-auto h-8 w-8 text-brand-400" />
          <p className="mt-3 text-sm font-semibold text-navy-950">No diagnosis recorded yet</p>
          <p className="mt-1 text-xs text-slate-500">
            Click <strong>Run Diagnosis</strong> above to synthesize live monitoring, drift,
            reliability, fairness, and SHAP evidence. Models without monitoring evidence are marked{" "}
            <strong>Insufficient Evidence — Monitoring Required</strong>.
          </p>
          <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
            <Link
              to="/monitoring"
              className="rounded-xl border border-brand-200 bg-brand-50 px-3 py-1.5 text-xs font-semibold text-brand-700 hover:bg-brand-100"
            >
              Live Monitoring →
            </Link>
            <Link
              to="/drift"
              className="rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-navy-900 hover:bg-slate-50"
            >
              Drift Detection →
            </Link>
            <Link
              to="/reliability"
              className="rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-navy-900 hover:bg-slate-50"
            >
              Reliability &amp; Fairness →
            </Link>
          </div>
        </div>
      ) : (
        <>
          {/* Overall Status Summary */}
          <div className={`rounded-2xl border bg-white p-5 shadow-sm ${overallMeta.border}`}>
            <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`inline-flex whitespace-nowrap rounded-full px-2.5 py-0.5 text-xs font-semibold ${overallMeta.cls}`}
                  >
                    {overallMeta.label}
                  </span>
                  <span className="text-xs font-medium text-slate-500">
                    v{currentDiag.version_number} · {currentDiag.source_type.replace(/_/g, " ")} ·{" "}
                    {currentDiag.window_label === "all" ? "all time" : currentDiag.window_label} ·{" "}
                    {fmtTime(currentDiag.created_at)}
                  </span>
                </div>
                <p className="text-base font-semibold text-navy-950">{currentDiag.summary}</p>
              </div>

              <div className="flex shrink-0 flex-wrap gap-2 text-xs">
                <span className="rounded-lg bg-slate-50 px-2.5 py-1.5 font-medium text-slate-700 ring-1 ring-slate-200">
                  Findings: <strong className="text-navy-950">{currentDiag.findings.length}</strong>
                </span>
                <span className="rounded-lg bg-slate-50 px-2.5 py-1.5 font-medium text-slate-700 ring-1 ring-slate-200">
                  Actions:{" "}
                  <strong className="text-navy-950">{currentDiag.recommendations.length}</strong>
                </span>
              </div>
            </div>

            {currentDiag.fallback_reason ? (
              <div className="mt-3 flex items-start gap-2 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800 ring-1 ring-amber-200">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>{currentDiag.fallback_reason}</span>
              </div>
            ) : null}

            {currentDiag.stale_warnings.length > 0 ? (
              <div className="mt-3 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800 ring-1 ring-amber-200">
                <p className="flex items-center gap-1.5 font-semibold">
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                  Compatibility &amp; staleness notices
                </p>
                <ul className="mt-1 list-disc space-y-0.5 pl-5">
                  {currentDiag.stale_warnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </div>
            ) : null}

            {currentDiag.contradictions.length > 0 ? (
              <div className="mt-3 rounded-lg bg-brand-50/70 px-3 py-2 text-xs text-navy-900 ring-1 ring-brand-100">
                <p className="flex items-center gap-1.5 font-semibold text-brand-800">
                  <Info className="h-3.5 w-3.5 shrink-0" />
                  Cross-signal nuances
                </p>
                <ul className="mt-1 list-disc space-y-0.5 pl-5 text-slate-700">
                  {currentDiag.contradictions.map((c, i) => (
                    <li key={i}>{c}</li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>

          {/* Two-column Main Body: Findings + Recovery Handoff / Q&A */}
          <div className="grid gap-6 lg:grid-cols-12">
            {/* Key Findings */}
            <section className="space-y-4 lg:col-span-7">
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
                  Key Findings
                </h2>

                {currentDiag.findings.length === 0 ? (
                  <div className="mt-4 flex items-center gap-2.5 rounded-xl bg-emerald-50 p-4 text-sm text-emerald-800 ring-1 ring-emerald-200">
                    <CheckCircle2 className="h-5 w-5 shrink-0" />
                    <span>No active drift, data-quality, fairness, or performance issues detected.</span>
                  </div>
                ) : (
                  <div className="mt-4 space-y-3">
                    {currentDiag.findings.map((f, idx) => (
                      <article
                        key={`${f.kind}-${idx}`}
                        className="rounded-xl border border-slate-200 bg-slate-50/60 p-4"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-3 sm:flex-nowrap">
                          <div className="min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-2">
                              <h3 className="text-sm font-semibold text-navy-950">{f.title}</h3>
                              <span
                                className={`whitespace-nowrap rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                                  SEVERITY_STYLE[f.severity] ?? SEVERITY_STYLE.low
                                }`}
                              >
                                {f.severity}
                              </span>
                            </div>
                            <p className="mt-1 text-xs leading-relaxed text-slate-600">
                              {f.summary}
                            </p>
                          </div>

                          <Link
                            to={f.target_route}
                            className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-brand-700 hover:border-brand-300 hover:bg-brand-50"
                          >
                            View Evidence
                            <ArrowRight className="h-3.5 w-3.5" />
                          </Link>
                        </div>

                        <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-slate-500">
                          <span>
                            Evidence strength:{" "}
                            <strong className="text-navy-900">{f.evidence_strength}</strong>
                          </span>
                          <span className="flex flex-wrap items-center gap-1">
                            {f.evidence_ids.map((eid) => (
                              <code
                                key={eid}
                                className="rounded bg-white px-1.5 py-0.5 font-mono text-[10px] text-slate-600 ring-1 ring-slate-200"
                              >
                                {eid}
                              </code>
                            ))}
                          </span>
                        </div>

                        {f.contributing_factors.length > 0 ? (
                          <p className="mt-2 text-[11px] text-slate-500">
                            <span className="font-semibold text-slate-600">Possible factors:</span>{" "}
                            {f.contributing_factors.join(" · ")}
                          </p>
                        ) : null}
                      </article>
                    ))}
                  </div>
                )}
              </div>

              {/* Recommendations & Lifecycle */}
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
                  Recommended Actions
                </h2>
                <div className="mt-4 space-y-3">
                  {currentDiag.recommendations.map((rec) => {
                    const draft = recDrafts[rec.id] ?? {
                      status: rec.status,
                      note: rec.verification_note,
                    };
                    const dirty =
                      draft.status !== rec.status || draft.note !== rec.verification_note;
                    const errMsg = recErrors[rec.id];
                    return (
                      <div
                        key={rec.id}
                        className="rounded-xl border border-slate-200 bg-white p-4"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-2">
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-2">
                              <span className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-600 text-[10px] font-bold text-white">
                                {rec.priority}
                              </span>
                              <h3 className="text-sm font-semibold text-navy-950">
                                {rec.action_title}
                              </h3>
                              {rec.resolution_type ? (
                                <span
                                  className={`whitespace-nowrap rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                                    rec.resolution_type === "verified_resolution"
                                      ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                                      : "bg-slate-100 text-slate-600 ring-1 ring-slate-200"
                                  }`}
                                >
                                  {rec.resolution_type === "verified_resolution"
                                    ? "Verified resolution"
                                    : "Manual acknowledgement"}
                                </span>
                              ) : null}
                            </div>
                            <p className="mt-1 pl-7 text-xs text-slate-600">{rec.purpose}</p>
                          </div>

                          <Link
                            to={rec.target_route}
                            className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg bg-slate-50 px-2.5 py-1 text-[11px] font-semibold text-navy-900 ring-1 ring-slate-200 hover:bg-brand-50 hover:text-brand-700"
                          >
                            {ROUTE_LABEL[rec.target_route] ?? "Open Module"}
                            <ArrowRight className="h-3 w-3" />
                          </Link>
                        </div>

                        <div className="mt-3 flex flex-col gap-2 border-t border-slate-100 pt-3 sm:flex-row sm:items-center">
                          <select
                            aria-label={`Status for ${rec.action_title}`}
                            value={draft.status}
                            onChange={(e) =>
                              setRecDrafts((prev) => ({
                                ...prev,
                                [rec.id]: {
                                  status: e.target.value as RecommendationItem["status"],
                                  note: draft.note,
                                },
                              }))
                            }
                            className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-navy-900 focus:border-brand-600 focus:outline-none"
                          >
                            {REC_STATUS_OPTIONS.map((opt) => (
                              <option key={opt.value} value={opt.value}>
                                {opt.label}
                              </option>
                            ))}
                          </select>

                          <input
                            type="text"
                            value={draft.note}
                            onChange={(e) =>
                              setRecDrafts((prev) => ({
                                ...prev,
                                [rec.id]: { status: draft.status, note: e.target.value },
                              }))
                            }
                            placeholder={
                              draft.status === "resolved"
                                ? "Required verification note (5+ chars)..."
                                : "Optional note..."
                            }
                            className="min-w-0 flex-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-navy-900 placeholder:text-slate-400 focus:border-brand-600 focus:outline-none"
                          />

                          <button
                            type="button"
                            disabled={!dirty || updateRecMutation.isPending}
                            onClick={() => handleSaveRec(rec)}
                            className="shrink-0 whitespace-nowrap rounded-lg bg-navy-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-navy-800 disabled:cursor-not-allowed disabled:opacity-40"
                          >
                            {recSaved === rec.id ? "Saved" : "Save"}
                          </button>
                        </div>

                        {errMsg ? (
                          <p className="mt-2 text-xs font-medium text-red-600">{errMsg}</p>
                        ) : null}
                      </div>
                    );
                  })}
                </div>
              </div>
            </section>

            {/* Right Rail: Model Recovery Handoff + Contextual Q&A */}
            <aside className="space-y-4 lg:col-span-5">
              {/* Recovery Handoff */}
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <GitBranch className="h-4 w-4 shrink-0 text-brand-600" />
                    <h2 className="whitespace-nowrap text-sm font-bold uppercase tracking-wide text-slate-500">
                      Recovery Handoff
                    </h2>
                  </div>
                  <span
                    className={`whitespace-nowrap rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                      currentDiag.recovery_handoff.retraining_recommended
                        ? "bg-red-50 text-red-700 ring-1 ring-red-200"
                        : "bg-slate-100 text-slate-600 ring-1 ring-slate-200"
                    }`}
                  >
                    {currentDiag.recovery_handoff.retraining_recommended
                      ? "Retraining evaluation advised"
                      : "Retraining not advised"}
                  </span>
                </div>

                <dl className="mt-3 space-y-2 text-xs">
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Target version</dt>
                    <dd className="font-mono font-semibold text-navy-950">
                      v{currentDiag.recovery_handoff.version_number} (MLflow #
                      {currentDiag.recovery_handoff.mlflow_version})
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Proposed next action</dt>
                    <dd className="mt-0.5 font-medium text-navy-950">
                      {currentDiag.recovery_handoff.proposed_action}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Required validation checks</dt>
                    <ul className="mt-1 list-disc space-y-0.5 pl-4 text-slate-600">
                      {currentDiag.recovery_handoff.required_validation_checks.map((chk, i) => (
                        <li key={i}>{chk}</li>
                      ))}
                    </ul>
                  </div>
                </dl>

                <Link
                  to="/retraining"
                  className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-lg border border-brand-200 bg-brand-50 px-3 py-2 text-xs font-semibold text-brand-700 hover:bg-brand-100"
                >
                  Open Module 07 (Recovery)
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>

              {/* Grounded Read-Only Q&A */}
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <HelpCircle className="h-4 w-4 text-brand-600" />
                    <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
                      Contextual Q&amp;A
                    </h2>
                  </div>
                  <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-600">
                    Read-only
                  </span>
                </div>

                <p className="mt-1.5 text-xs text-slate-500">
                  Grounded strictly in this diagnosis&apos;s evidence packet. Never executes model
                  changes.
                </p>

                <div className="mt-3 flex flex-wrap gap-1.5">
                  {QUICK_QUESTIONS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => handleAsk(q)}
                      className="rounded-full bg-slate-100 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-brand-50 hover:text-brand-700"
                    >
                      {q}
                    </button>
                  ))}
                </div>

                <form
                  className="mt-3 flex gap-2"
                  onSubmit={(e) => {
                    e.preventDefault();
                    handleAsk();
                  }}
                >
                  <input
                    type="text"
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    placeholder="Ask about findings, fairness, or retraining..."
                    className="min-w-0 flex-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-navy-900 placeholder:text-slate-400 focus:border-brand-600 focus:bg-white focus:outline-none"
                  />
                  <button
                    type="submit"
                    disabled={question.trim().length < 3 || askMutation.isPending}
                    className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-brand-600 px-3 py-2 text-xs font-semibold text-white hover:bg-brand-700 disabled:opacity-40"
                    aria-label="Ask question"
                  >
                    <Send className="h-3.5 w-3.5" />
                  </button>
                </form>

                {qaResult ? (
                  <div className="mt-4 space-y-3 rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 text-xs">
                    {qaResult.fallback_reason ? (
                      <p className="flex items-start gap-1.5 rounded-lg bg-amber-50 p-2 text-[11px] text-amber-800 ring-1 ring-amber-200">
                        <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                        <span>{qaResult.fallback_reason}</span>
                      </p>
                    ) : null}

                    <div>
                      <p className="font-semibold text-navy-950">Facts</p>
                      <ul className="mt-1 list-disc space-y-0.5 pl-4 text-slate-700">
                        {qaResult.facts.map((item, i) => (
                          <li key={i}>{item}</li>
                        ))}
                      </ul>
                    </div>

                    {qaResult.hypotheses.length > 0 ? (
                      <div>
                        <p className="font-semibold text-navy-950">Hypotheses (not causal proof)</p>
                        <ul className="mt-1 list-disc space-y-0.5 pl-4 text-slate-700">
                          {qaResult.hypotheses.map((item, i) => (
                            <li key={i}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    ) : null}

                    {qaResult.insufficient_information.length > 0 ? (
                      <div>
                        <p className="font-semibold text-amber-800">Insufficient information</p>
                        <ul className="mt-1 list-disc space-y-0.5 pl-4 text-amber-900/90">
                          {qaResult.insufficient_information.map((item, i) => (
                            <li key={i}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    ) : null}

                    <div className="flex flex-wrap items-center gap-1 border-t border-slate-200 pt-2">
                      <span className="text-[10px] font-semibold uppercase text-slate-500">
                        Cited:
                      </span>
                      {qaResult.cited_evidence_ids.map((eid) => (
                        <code
                          key={eid}
                          className="rounded bg-white px-1.5 py-0.5 font-mono text-[10px] text-slate-600 ring-1 ring-slate-200"
                        >
                          {eid}
                        </code>
                      ))}
                    </div>
                  </div>
                ) : null}
              </div>
            </aside>
          </div>
        </>
      )}
    </div>
  );
}
