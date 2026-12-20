import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  GitBranch,
  History,
  Play,
  RefreshCw,
  ShieldCheck,
  Square,
  XCircle,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { subscribeToEvents, type RetrainingJobItem } from "../api/client";
import {
  useApproveRetrainingJob,
  useCancelRetrainingJob,
  useDiagnoses,
  useModelDetail,
  useModels,
  useRecoveryEligibility,
  useRejectRetrainingJob,
  useRetrainingJobs,
  useRollbackModel,
  useStartRetrainingJob,
} from "../api/hooks";

interface RecoveryRetrainingPageProps {
  selectedModelId: string | null;
  onSelectModel: (id: string | null) => void;
}

const OUTCOME_META: Record<string, { label: string; cls: string }> = {
  continue_monitoring: {
    label: "Continue monitoring",
    cls: "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200",
  },
  collect_labels: {
    label: "Collect verified labels",
    cls: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
  },
  investigate_data_quality: {
    label: "Investigate data quality",
    cls: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
  },
  review_fairness: {
    label: "Review fairness disparities",
    cls: "bg-brand-50 text-brand-700 ring-1 ring-brand-200",
  },
  retraining_recommended: {
    label: "Retraining recommended",
    cls: "bg-red-50 text-red-700 ring-1 ring-red-200",
  },
  retraining_blocked: {
    label: "Retraining blocked",
    cls: "bg-slate-100 text-slate-700 ring-1 ring-slate-300",
  },
};

const ACTION_BADGE: Record<string, string> = {
  required: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
  blocked: "bg-red-50 text-red-700 ring-1 ring-red-200",
  ready: "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200",
  recommended: "bg-brand-50 text-brand-700 ring-1 ring-brand-200",
  available: "bg-slate-100 text-slate-700 ring-1 ring-slate-200",
};

const GATE_BADGE: Record<string, { label: string; cls: string }> = {
  candidate_eligible: {
    label: "Candidate eligible",
    cls: "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200",
  },
  retain_champion: {
    label: "Retain champion",
    cls: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
  },
  blocked: {
    label: "Blocked",
    cls: "bg-slate-100 text-slate-700 ring-1 ring-slate-300",
  },
  failed: {
    label: "Failed",
    cls: "bg-red-50 text-red-700 ring-1 ring-red-200",
  },
  pending: {
    label: "In progress",
    cls: "bg-sky-50 text-sky-700 ring-1 ring-sky-200",
  },
};

function fmtNum(v: number | null | undefined, digits = 4): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  return v.toFixed(digits);
}

function fmtCI(ci: [number, number] | null | undefined): string {
  if (!ci) return "";
  return `[${ci[0].toFixed(3)}, ${ci[1].toFixed(3)}]`;
}

export function RecoveryRetrainingPage({
  selectedModelId,
  onSelectModel,
}: RecoveryRetrainingPageProps) {
  const { data: models } = useModels();
  const activeModelId = selectedModelId ?? models?.[0]?.id ?? null;

  useEffect(() => {
    if (!selectedModelId && models?.[0]?.id) {
      onSelectModel(models[0].id);
    }
  }, [selectedModelId, models, onSelectModel]);

  const [runSource, setRunSource] = useState<"benchmark_recovery" | "production_recovery">(
    "benchmark_recovery"
  );
  const [selectedDiagId, setSelectedDiagId] = useState<string>("");
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [algorithm, setAlgorithm] = useState<string>("");
  const [useRecent, setUseRecent] = useState(true);
  const [recencyWeight, setRecencyWeight] = useState(false);
  const [classWeight, setClassWeight] = useState(false);
  const [hyperparamTune, setHyperparamTune] = useState(false);
  const [probCal, setProbCal] = useState(false);
  const [thresholdOpt, setThresholdOpt] = useState(true);
  const [fairMit, setFairMit] = useState(false);
  const [evalMode, setEvalMode] = useState<"auto" | "locked_test_only">("auto");
  const [seed, setSeed] = useState(42);
  const [decisionNote, setDecisionNote] = useState("");
  const [rollbackTargetId, setRollbackTargetId] = useState("");
  const [feedback, setFeedback] = useState<{ kind: "ok" | "err"; msg: string } | null>(null);

  const { data: modelDetail } = useModelDetail(activeModelId);
  const { data: diagnoses } = useDiagnoses(activeModelId);
  const { data: eligibility } = useRecoveryEligibility(
    activeModelId,
    selectedDiagId || null,
    runSource
  );
  const { data: jobs, refetch: refetchJobs } = useRetrainingJobs(activeModelId, "all");

  const startMutation = useStartRetrainingJob();
  const cancelMutation = useCancelRetrainingJob();
  const approveMutation = useApproveRetrainingJob();
  const rejectMutation = useRejectRetrainingJob();
  const rollbackMutation = useRollbackModel();

  useEffect(() => {
    setSelectedDiagId("");
    setSelectedJobId(null);
    setAlgorithm("");
    setRollbackTargetId("");
    setFeedback(null);
  }, [activeModelId]);

  useEffect(() => {
    if (!algorithm && eligibility?.champion_algorithm) {
      setAlgorithm(eligibility.champion_algorithm);
    }
  }, [eligibility?.champion_algorithm, algorithm]);

  // SSE subscription for live progress updates
  useEffect(() => {
    if (!activeModelId) return;
    return subscribeToEvents(`/models/${activeModelId}/retraining/stream`, (event) => {
      if (event === "retraining_progress") void refetchJobs();
    });
  }, [activeModelId, refetchJobs]);

  const orderedJobs = useMemo(() => (jobs ? [...jobs].reverse() : []), [jobs]);
  const currentJob: RetrainingJobItem | null = useMemo(() => {
    if (!jobs?.length) return null;
    if (selectedJobId) {
      return jobs.find((j) => j.id === selectedJobId) ?? jobs[0];
    }
    return jobs[0];
  }, [jobs, selectedJobId]);

  const isRegression = modelDetail?.task_type === "regression";
  const runningJob = jobs?.find((j) => j.status === "queued" || j.status === "running");

  const chartData = useMemo(() => {
    const ch = currentJob?.comparison?.champion?.metrics;
    const ca = currentJob?.comparison?.candidate?.metrics;
    if (!ch || !ca) return [];
    if (isRegression) {
      return [
        { metric: "MAE", Champion: ch.mae ?? 0, Challenger: ca.mae ?? 0 },
        { metric: "RMSE", Champion: ch.rmse ?? 0, Challenger: ca.rmse ?? 0 },
        { metric: "R²", Champion: ch.r2 ?? 0, Challenger: ca.r2 ?? 0 },
      ];
    }
    return [
      { metric: "Accuracy", Champion: ch.accuracy ?? 0, Challenger: ca.accuracy ?? 0 },
      { metric: "Precision", Champion: ch.precision ?? 0, Challenger: ca.precision ?? 0 },
      { metric: "Recall", Champion: ch.recall ?? 0, Challenger: ca.recall ?? 0 },
      { metric: "F1", Champion: ch.f1 ?? 0, Challenger: ca.f1 ?? 0 },
      { metric: "ROC-AUC", Champion: ch.roc_auc ?? 0, Challenger: ca.roc_auc ?? 0 },
    ];
  }, [currentJob?.comparison, isRegression]);

  const rollbackCandidates = (modelDetail?.versions ?? []).filter(
    (v) => !v.is_active_champion && v.lifecycle_status !== "rejected"
  );

  const handleStart = () => {
    if (!activeModelId) return;
    setFeedback(null);
    startMutation.mutate(
      {
        modelId: activeModelId,
        payload: {
          source_diagnosis_id: selectedDiagId || eligibility?.source_diagnosis_id || null,
          run_source: runSource,
          algorithm: algorithm || undefined,
          use_recent_verified_labels: useRecent,
          recency_weighting: recencyWeight,
          class_weighting: isRegression ? false : classWeight,
          hyperparam_tuning: hyperparamTune,
          probability_calibration: isRegression ? false : probCal,
          threshold_optimization: isRegression ? false : thresholdOpt,
          fairness_mitigation: isRegression ? false : fairMit,
          eval_window_mode: evalMode,
          random_seed: seed,
        },
      },
      {
        onSuccess: (job) => {
          setSelectedJobId(job.id);
          setFeedback({
            kind: job.status === "blocked" ? "err" : "ok",
            msg:
              job.status === "blocked"
                ? job.blocked_reason ?? "Job blocked."
                : `Started job #${job.id.slice(0, 8)} (${job.run_source.replace(/_/g, " ")}).`,
          });
        },
        onError: (err) => {
          setFeedback({
            kind: "err",
            msg: err instanceof Error ? err.message : "Failed to start retraining job.",
          });
        },
      }
    );
  };

  const handleApprove = () => {
    if (!activeModelId || !currentJob) return;
    setFeedback(null);
    approveMutation.mutate(
      { modelId: activeModelId, jobId: currentJob.id, note: decisionNote },
      {
        onSuccess: () => {
          setDecisionNote("");
          setFeedback({
            kind: "ok",
            msg: "Approved candidate promoted to @champion. Live Monitoring now uses the new version.",
          });
        },
        onError: (err) =>
          setFeedback({
            kind: "err",
            msg: err instanceof Error ? err.message : "Promotion failed.",
          }),
      }
    );
  };

  const handleReject = () => {
    if (!activeModelId || !currentJob) return;
    setFeedback(null);
    rejectMutation.mutate(
      { modelId: activeModelId, jobId: currentJob.id, note: decisionNote },
      {
        onSuccess: () => {
          setDecisionNote("");
          setFeedback({ kind: "ok", msg: "Candidate rejected. Current champion retained." });
        },
        onError: (err) =>
          setFeedback({
            kind: "err",
            msg: err instanceof Error ? err.message : "Rejection failed.",
          }),
      }
    );
  };

  const handleRollback = () => {
    if (!activeModelId || !rollbackTargetId) return;
    setFeedback(null);
    rollbackMutation.mutate(
      {
        modelId: activeModelId,
        targetVersionId: rollbackTargetId,
        reason: decisionNote.trim() || "Rollback initiated from Model Recovery.",
      },
      {
        onSuccess: () => {
          setRollbackTargetId("");
          setDecisionNote("");
          setFeedback({
            kind: "ok",
            msg: "Rolled back @champion to the selected verified historical version.",
          });
        },
        onError: (err) =>
          setFeedback({
            kind: "err",
            msg: err instanceof Error ? err.message : "Rollback failed.",
          }),
      }
    );
  };

  const outcomeMeta = OUTCOME_META[eligibility?.outcome ?? "continue_monitoring"];
  const gateMeta = currentJob ? GATE_BADGE[currentJob.gate_decision] ?? GATE_BADGE.pending : null;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-brand-600/10 text-brand-700">
              <RefreshCw className="h-4 w-4" />
            </span>
            <h1 className="text-2xl font-bold tracking-tight text-navy-950">
              Model Recovery &amp; Retraining
            </h1>
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Controlled retraining, independent Champion-vs-Challenger gates, and approval-gated
            promotion. Synthetic drift labels are never used for retraining.
          </p>
        </div>

        {eligibility ? (
          <span
            className={`inline-flex w-fit whitespace-nowrap rounded-full px-3 py-1 text-xs font-semibold ${outcomeMeta.cls}`}
          >
            {outcomeMeta.label}
          </span>
        ) : null}
      </div>

      {/* Selector Bar */}
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="grid gap-3 md:grid-cols-3">
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-600">Model</label>
            <select
              value={activeModelId ?? ""}
              onChange={(e) => onSelectModel(e.target.value || null)}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm font-medium text-navy-900 focus:border-brand-600 focus:outline-none"
            >
              {(models ?? []).map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.task_type === "regression" ? "REG" : "CLF"})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-600">
              Source Diagnosis
            </label>
            <select
              value={selectedDiagId}
              onChange={(e) => setSelectedDiagId(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-navy-900 focus:border-brand-600 focus:outline-none"
            >
              <option value="">Latest diagnosis</option>
              {(diagnoses ?? []).map((d) => (
                <option key={d.id} value={d.id}>
                  v{d.version_number} · {d.source_type.replace(/_/g, " ")} ({d.overall_status})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-600">
              Recovery History Scope
            </label>
            <select
              value={runSource}
              onChange={(e) => setRunSource(e.target.value as typeof runSource)}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-navy-900 focus:border-brand-600 focus:outline-none"
            >
              <option value="benchmark_recovery">Benchmark recovery</option>
              <option value="production_recovery">Production recovery</option>
            </select>
          </div>
        </div>

        {eligibility ? (
          <div className="mt-3 space-y-2.5 border-t border-slate-100 pt-3">
            <div className="flex flex-wrap gap-3 text-xs text-slate-600">
              <span>
                Active champion:{" "}
                <strong className="font-mono text-navy-950">
                  v{eligibility.champion_version_number} ({eligibility.champion_algorithm})
                </strong>
              </span>
              <span>
                Verified recent labels:{" "}
                <strong className="text-navy-950">{eligibility.verified_recent_labels_count}</strong>
              </span>
              <span>
                Excluded synthetic drift:{" "}
                <strong className="text-navy-950">{eligibility.synthetic_rows_excluded_count}</strong>
              </span>
              <span>
                Eval split:{" "}
                <strong className="text-navy-950">
                  {eligibility.fresh_holdout_available
                    ? "fresh_holdout available"
                    : `locked_test_set (reused ${eligibility.locked_test_eval_count}×)`}
                </strong>
              </span>
            </div>
            {eligibility.recovery_mode ? (
              <div
                className={`flex flex-wrap items-center justify-between gap-2 rounded-xl px-3 py-2 text-xs ring-1 ${
                  eligibility.recovery_mode === "evidence_supported"
                    ? "bg-emerald-50 text-emerald-900 ring-emerald-200"
                    : eligibility.recovery_mode === "blocked"
                      ? "bg-amber-50 text-amber-900 ring-amber-200"
                      : "bg-slate-50 text-slate-800 ring-slate-200"
                }`}
              >
                <span>
                  <strong>
                    {eligibility.recovery_mode === "evidence_supported"
                      ? "Evidence-Supported Recovery:"
                      : eligibility.recovery_mode === "blocked"
                        ? "Production Recovery Blocked:"
                        : "Experimental Benchmark Retraining:"}
                  </strong>{" "}
                  {eligibility.retraining_rationale ?? eligibility.blocked_reason}
                </span>
                {eligibility.recovery_mode !== "evidence_supported" ? (
                  <Link
                    to="/monitoring"
                    className="shrink-0 font-semibold text-brand-700 hover:underline"
                  >
                    Collect Monitoring Evidence →
                  </Link>
                ) : null}
              </div>
            ) : null}
          </div>
        ) : null}
      </div>

      {feedback ? (
        <div
          className={`flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-medium ring-1 ${
            feedback.kind === "ok"
              ? "bg-emerald-50 text-emerald-800 ring-emerald-200"
              : "bg-red-50 text-red-700 ring-red-200"
          }`}
        >
          {feedback.kind === "ok" ? (
            <CheckCircle2 className="h-4 w-4 shrink-0" />
          ) : (
            <AlertCircle className="h-4 w-4 shrink-0" />
          )}
          <span>{feedback.msg}</span>
        </div>
      ) : null}

      {/* Top Two-Column: Eligibility + Launch Controls */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Recommended Recovery Actions */}
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-5">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
              Recommended Actions
            </h2>
            <Link
              to="/diagnosis"
              className="inline-flex items-center gap-1 text-xs font-semibold text-brand-700 hover:underline"
            >
              View Diagnosis
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          <div className="mt-4 space-y-2.5">
            {(eligibility?.actions ?? []).map((act) => (
              <div
                key={act.key}
                className="rounded-xl border border-slate-200 bg-slate-50/70 p-3"
              >
                <div className="flex items-start justify-between gap-2">
                  <p className="text-sm font-semibold text-navy-950">{act.title}</p>
                  <span
                    className={`shrink-0 whitespace-nowrap rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                      ACTION_BADGE[act.status] ?? ACTION_BADGE.available
                    }`}
                  >
                    {act.status}
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-600">{act.detail}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Controlled Retraining Configuration */}
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-7">
          <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
            Controlled Recovery Configuration
          </h2>

          <div className="mt-4 grid gap-3 sm:grid-cols-3">
            <div className="sm:col-span-2">
              <label className="mb-1 block text-xs font-semibold text-slate-600">
                Candidate Algorithm
              </label>
              <select
                value={algorithm}
                onChange={(e) => setAlgorithm(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium text-navy-900"
              >
                {(eligibility?.compatible_algorithms ?? []).map((a) => (
                  <option key={a.key} value={a.key}>
                    {a.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="mb-1 block text-xs font-semibold text-slate-600">Seed</label>
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value) || 42)}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-navy-900"
              />
            </div>
          </div>

          <div className="mt-4 grid gap-2 sm:grid-cols-2 text-xs">
            <label className="flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2">
              <input
                type="checkbox"
                checked={useRecent}
                onChange={(e) => setUseRecent(e.target.checked)}
                className="accent-brand-600"
              />
              <span>Include verified recent labels</span>
            </label>
            <label className="flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2">
              <input
                type="checkbox"
                checked={recencyWeight}
                onChange={(e) => setRecencyWeight(e.target.checked)}
                className="accent-brand-600"
              />
              <span>Recency sample weighting</span>
            </label>
            <label className="flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2">
              <input
                type="checkbox"
                checked={hyperparamTune}
                onChange={(e) => setHyperparamTune(e.target.checked)}
                className="accent-brand-600"
              />
              <span>Val-guided hyperparameter tuning</span>
            </label>
            <label
              className={`flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 ${
                isRegression ? "opacity-50" : ""
              }`}
            >
              <input
                type="checkbox"
                disabled={isRegression}
                checked={!isRegression && classWeight}
                onChange={(e) => setClassWeight(e.target.checked)}
                className="accent-brand-600"
              />
              <span>Balanced class weighting</span>
            </label>
            <label
              className={`flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 ${
                isRegression ? "opacity-50" : ""
              }`}
            >
              <input
                type="checkbox"
                disabled={isRegression}
                checked={!isRegression && probCal}
                onChange={(e) => setProbCal(e.target.checked)}
                className="accent-brand-600"
              />
              <span>Sigmoid probability calibration</span>
            </label>
            <label
              className={`flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 ${
                isRegression ? "opacity-50" : ""
              }`}
            >
              <input
                type="checkbox"
                disabled={isRegression}
                checked={!isRegression && thresholdOpt}
                onChange={(e) => setThresholdOpt(e.target.checked)}
                className="accent-brand-600"
              />
              <span>Threshold tuning (val_set only)</span>
            </label>
            <label
              className={`flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 ${
                isRegression || !modelDetail?.sensitive_columns?.length ? "opacity-50" : ""
              }`}
            >
              <input
                type="checkbox"
                disabled={isRegression || !modelDetail?.sensitive_columns?.length}
                checked={!isRegression && fairMit}
                onChange={(e) => setFairMit(e.target.checked)}
                className="accent-brand-600"
              />
              <span>Group-aware fairness reweighting</span>
            </label>
            <div className="flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-1.5">
              <span className="shrink-0 text-slate-600">Eval:</span>
              <select
                value={evalMode}
                onChange={(e) => setEvalMode(e.target.value as typeof evalMode)}
                className="min-w-0 flex-1 bg-transparent text-xs font-medium text-navy-900 focus:outline-none"
              >
                <option value="auto">Auto (fresh holdout preferred)</option>
                <option value="locked_test_only">Locked test set</option>
              </select>
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
            <span className="text-[11px] text-slate-500">
              Mac-safe caps: max 160 trees, 3 tuning candidates, 1 active job per model.
            </span>

            <div className="flex items-center gap-2">
              {runningJob ? (
                <button
                  type="button"
                  onClick={() =>
                    activeModelId &&
                    cancelMutation.mutate({ modelId: activeModelId, jobId: runningJob.id })
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2 text-xs font-semibold text-red-700 hover:bg-red-100"
                >
                  <Square className="h-3.5 w-3.5" />
                  Cancel Running Job
                </button>
              ) : null}

              <button
                type="button"
                disabled={
                  !activeModelId ||
                  startMutation.isPending ||
                  Boolean(runningJob) ||
                  (eligibility ? !eligibility.retraining_allowed : false)
                }
                onClick={handleStart}
                className="inline-flex items-center gap-2 rounded-lg bg-brand-600 px-4 py-2 text-xs font-semibold text-white hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                {startMutation.isPending ? "Starting..." : "Train & Evaluate Challenger"}
              </button>
            </div>
          </div>
        </section>
      </div>

      {/* Job History Selector */}
      {orderedJobs.length > 0 ? (
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1 text-xs font-semibold text-slate-500">
            <History className="h-3.5 w-3.5" />
            Jobs:
          </span>
          {orderedJobs.map((j, idx) => (
            <button
              key={j.id}
              type="button"
              onClick={() => setSelectedJobId(j.id)}
              className={`whitespace-nowrap rounded-full px-3 py-1 text-xs font-medium transition-colors ${
                j.id === currentJob?.id
                  ? "bg-navy-900 text-white"
                  : "bg-white text-slate-600 ring-1 ring-slate-200 hover:bg-slate-100"
              }`}
            >
              #{idx + 1} · {j.run_source === "benchmark_recovery" ? "Bench" : "Prod"} ·{" "}
              {j.status === "completed" ? j.gate_decision.replace(/_/g, " ") : j.status}
            </button>
          ))}
        </div>
      ) : null}

      {/* Selected Job Progress, Comparison & Gate */}
      {currentJob ? (
        <div className="space-y-6">
          {/* Progress Bar */}
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-xs font-semibold text-slate-500">
                  Job #{currentJob.id.slice(0, 8)}
                </span>
                {gateMeta ? (
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${gateMeta.cls}`}
                  >
                    {gateMeta.label}
                  </span>
                ) : null}
                <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                  {currentJob.run_source.replace(/_/g, " ")}
                </span>
                <span className="text-xs text-slate-500">
                  Stage: <strong className="text-navy-900">{currentJob.current_stage}</strong>
                </span>
              </div>
              <span className="font-mono text-xs font-bold text-brand-700">
                {currentJob.progress_pct}%
              </span>
            </div>

            <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-slate-100">
              <div
                className={`h-full transition-all duration-300 ${
                  currentJob.status === "failed" || currentJob.status === "cancelled"
                    ? "bg-red-500"
                    : currentJob.gate_decision === "candidate_eligible"
                      ? "bg-emerald-500"
                      : "bg-brand-600"
                }`}
                style={{ width: `${currentJob.progress_pct}%` }}
              />
            </div>

            {currentJob.error_message || currentJob.blocked_reason ? (
              <p className="mt-2.5 flex items-center gap-1.5 text-xs font-medium text-red-700">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                {currentJob.error_message || currentJob.blocked_reason}
              </p>
            ) : null}

            {currentJob.comparison?.holdout_reuse_warning ? (
              <p className="mt-2.5 flex items-center gap-1.5 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800 ring-1 ring-amber-200">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                <span>
                  Repeated evaluation against <strong>locked_test_set</strong> (eval #
                  {currentJob.holdout_eval_count}). Prefer collecting a fresh held-out window to
                  avoid iterative holdout overfitting.
                </span>
              </p>
            ) : null}
          </div>

          {/* Champion vs Challenger Comparison + Gate Checks */}
          {currentJob.comparison?.champion && currentJob.comparison?.candidate ? (
            <div className="grid gap-6 lg:grid-cols-12">
              <section className="min-w-0 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-7">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
                    Champion vs Challenger ({currentJob.comparison.evaluation_split_name}, n=
                    {currentJob.comparison.sample_count})
                  </h2>
                  <span className="font-mono text-xs text-slate-500">
                    {currentJob.comparison.primary_metric}:{" "}
                    <strong className="text-navy-950">
                      {(currentJob.comparison.primary_delta ?? 0) >= 0 ? "+" : ""}
                      {fmtNum(currentJob.comparison.primary_delta)}
                    </strong>
                  </span>
                </div>

                <div className="mt-4 h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="metric" tick={{ fontSize: 12, fill: "#334155" }} />
                      <YAxis tick={{ fontSize: 11, fill: "#64748b" }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      <Bar dataKey="Champion" fill="#0f172a" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Challenger" fill="#7c3aed" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                <div className="mt-4 overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-200 text-slate-500">
                      <tr>
                        <th className="py-2 pr-3 font-semibold">Metric</th>
                        <th className="py-2 pr-3 font-semibold">
                          Champion v{currentJob.comparison.champion.version_number}
                        </th>
                        <th className="py-2 font-semibold">
                          Challenger v{currentJob.comparison.candidate.version_number}
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      <tr>
                        <td className="py-2 pr-3 font-medium text-slate-700">Algorithm</td>
                        <td className="break-all py-2 pr-3 font-mono text-slate-600">
                          {currentJob.comparison.champion.algorithm}
                        </td>
                        <td className="break-all py-2 font-mono text-brand-700">
                          {currentJob.comparison.candidate.algorithm}
                        </td>
                      </tr>
                      <tr>
                        <td className="py-2 pr-3 font-medium text-slate-700">
                          {isRegression ? "RMSE (95% CI)" : "ROC-AUC (95% CI)"}
                        </td>
                        <td className="py-2 pr-3 font-mono text-slate-700">
                          {fmtNum(
                            currentJob.comparison.champion.metrics[
                              isRegression ? "rmse" : "roc_auc"
                            ]
                          )}{" "}
                          <span className="text-[10px] text-slate-400">
                            {fmtCI(
                              currentJob.comparison.champion.confidence_intervals[
                                isRegression ? "rmse" : "roc_auc"
                              ]
                            )}
                          </span>
                        </td>
                        <td className="py-2 font-mono text-navy-950">
                          {fmtNum(
                            currentJob.comparison.candidate.metrics[
                              isRegression ? "rmse" : "roc_auc"
                            ]
                          )}{" "}
                          <span className="text-[10px] text-slate-400">
                            {fmtCI(
                              currentJob.comparison.candidate.confidence_intervals[
                                isRegression ? "rmse" : "roc_auc"
                              ]
                            )}
                          </span>
                        </td>
                      </tr>
                      {currentJob.comparison.calibration ? (
                        <tr>
                          <td className="py-2 pr-3 font-medium text-slate-700">Brier / ECE</td>
                          <td className="py-2 pr-3 font-mono text-slate-700">
                            {fmtNum(currentJob.comparison.calibration.champion_brier)} /{" "}
                            {fmtNum(currentJob.comparison.calibration.champion_ece)}
                          </td>
                          <td className="py-2 font-mono text-navy-950">
                            {fmtNum(currentJob.comparison.calibration.candidate_brier)} /{" "}
                            {fmtNum(currentJob.comparison.calibration.candidate_ece)}
                          </td>
                        </tr>
                      ) : null}
                      <tr>
                        <td className="py-2 pr-3 font-medium text-slate-700">Latency p95</td>
                        <td className="py-2 pr-3 font-mono text-slate-700">
                          {fmtNum(currentJob.comparison.champion.latency_ms.p95, 3)} ms/row
                        </td>
                        <td className="py-2 font-mono text-navy-950">
                          {fmtNum(currentJob.comparison.candidate.latency_ms.p95, 3)} ms/row
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </section>

              {/* Validation Checks & Approval Controls */}
              <aside className="min-w-0 space-y-4 lg:col-span-5">
                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="h-4 w-4 text-brand-600" />
                    <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
                      Validation Gate Checks
                    </h2>
                  </div>

                  <div className="mt-3 space-y-2">
                    {currentJob.gate_checks.map((chk) => (
                      <div
                        key={chk.key}
                        className="flex items-start gap-2 rounded-xl border border-slate-100 bg-slate-50/70 p-2.5 text-xs"
                      >
                        {chk.passed ? (
                          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                        ) : (
                          <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
                        )}
                        <div>
                          <p className="font-semibold text-navy-950">{chk.label}</p>
                          <p className="mt-0.5 text-[11px] text-slate-600">{chk.detail}</p>
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="mt-4 border-t border-slate-100 pt-4">
                    <p className="text-xs font-semibold text-navy-950">
                      Deployment Approval:{" "}
                      <span className="font-mono text-brand-700">
                        {currentJob.approval_status}
                      </span>
                    </p>
                    {currentJob.approval_status === "pending" && currentJob.comparison?.scope_integrity_version !== 2 && (
                      <p className="mt-2 text-xs text-amber-800">This candidate predates the tightened independence checks. Create a new evaluation before approval.</p>
                    )}
                    <input
                      type="text"
                      value={decisionNote}
                      onChange={(e) => setDecisionNote(e.target.value)}
                      placeholder="Optional approval / rejection / rollback note..."
                      className="mt-2 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs focus:border-brand-600 focus:outline-none"
                    />

                    <div className="mt-3 flex flex-wrap gap-2">
                      <button
                        type="button"
                        disabled={
                          currentJob.gate_decision !== "candidate_eligible" ||
                          currentJob.approval_status !== "pending" ||
                          currentJob.comparison?.scope_integrity_version !== 2 ||
                          approveMutation.isPending
                        }
                        onClick={handleApprove}
                        className="flex-1 whitespace-nowrap rounded-lg bg-emerald-600 px-3 py-2 text-xs font-semibold text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        Approve &amp; Promote
                      </button>
                      <button
                        type="button"
                        disabled={
                          currentJob.status !== "completed" ||
                          currentJob.approval_status === "approved" ||
                          currentJob.approval_status === "rejected" ||
                          rejectMutation.isPending
                        }
                        onClick={handleReject}
                        className="flex-1 whitespace-nowrap rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs font-semibold text-red-700 hover:bg-red-100 disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        Reject Candidate
                      </button>
                    </div>
                  </div>
                </div>

                {/* Rollback Control */}
                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <div className="flex items-center gap-2">
                    <GitBranch className="h-4 w-4 text-brand-600" />
                    <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
                      Safe Rollback
                    </h2>
                  </div>
                  <div className="mt-3 flex flex-wrap gap-2 sm:flex-nowrap">
                    <select
                      value={rollbackTargetId}
                      onChange={(e) => setRollbackTargetId(e.target.value)}
                      className="min-w-0 flex-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2 text-xs text-navy-900"
                    >
                      <option value="">Select historical version...</option>
                      {rollbackCandidates.map((v) => (
                        <option key={v.id} value={v.id}>
                          v{v.version_number} · {v.algorithm} ({v.lifecycle_status})
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      disabled={!rollbackTargetId || rollbackMutation.isPending}
                      onClick={handleRollback}
                      className="shrink-0 whitespace-nowrap rounded-lg bg-navy-900 px-3 py-2 text-xs font-semibold text-white hover:bg-navy-800 disabled:opacity-40"
                    >
                      Rollback
                    </button>
                  </div>
                </div>
              </aside>
            </div>
          ) : null}
        </div>
      ) : (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center">
          <RefreshCw className="mx-auto h-8 w-8 text-brand-400" />
          <p className="mt-3 text-sm font-semibold text-navy-950">No recovery jobs yet</p>
          <p className="mt-1 text-xs text-slate-500">
            Configure a controlled candidate above and click{" "}
            <strong>Train &amp; Evaluate Challenger</strong> to run Champion-vs-Challenger gates.
          </p>
        </div>
      )}
    </div>
  );
}
