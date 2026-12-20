import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  CheckCircle2,
  Database,
  GitBranch,
  History,
  Play,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import {
  type ArtifactVerifyResult,
  type ModelVersionItem,
} from "../api/client";
import {
  useAlgorithms,
  useBenchmarks,
  useDatasets,
  useDeployments,
  useModelDetail,
  useModels,
  usePromoteVersion,
  useRollbackModel,
  useSeedBenchmarks,
  useTrainModel,
  useUploadDataset,
  useVerifyArtifact,
} from "../api/hooks";

type TabKey = "models" | "datasets" | "deployments";

function fmt(val: unknown, digits = 4): string {
  if (typeof val === "number" && Number.isFinite(val)) {
    return val.toFixed(digits);
  }
  return "—";
}

function MetricPairs({ taskType, metrics }: { taskType: string; metrics: Record<string, unknown> }) {
  const entries =
    taskType === "regression"
      ? [
          ["MAE", fmt(metrics.mae, 4)],
          ["RMSE", fmt(metrics.rmse, 4)],
          ["R²", fmt(metrics.r2, 4)],
          ["sMAPE %", fmt(metrics.smape_pct, 2)],
          ["Res Mean", fmt(metrics.residual_mean, 4)],
          ["Res Std", fmt(metrics.residual_std, 4)],
        ]
      : taskType === "binary_classification"
        ? [
            ["ROC-AUC", fmt(metrics.roc_auc, 4)],
            ["PR-AUC", fmt(metrics.pr_auc, 4)],
            ["F1", fmt(metrics.f1, 4)],
            ["Accuracy", fmt(metrics.accuracy, 4)],
            ["Brier", fmt(metrics.brier_score, 4)],
            ["ECE", fmt(metrics.ece, 4)],
          ]
        : [
            ["Accuracy", fmt(metrics.accuracy, 4)],
            ["F1 Macro", fmt(metrics.f1_macro, 4)],
            ["Precision", fmt(metrics.precision_macro, 4)],
            ["Recall", fmt(metrics.recall_macro, 4)],
            ["Log Loss", fmt(metrics.log_loss, 4)],
          ];

  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
      {entries.map(([k, v]) => (
        <div key={k} className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2">
          <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">{k}</p>
          <p className="mt-0.5 font-mono text-sm font-semibold text-navy-950">{v}</p>
        </div>
      ))}
    </div>
  );
}

export function ModelRegistryPage({
  selectedModelId,
  onSelectModel,
}: {
  selectedModelId: string | null;
  onSelectModel: (id: string | null) => void;
}) {
  const [activeTab, setActiveTab] = useState<TabKey>("models");
  const [banner, setBanner] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [showUpload, setShowUpload] = useState(false);
  const [showTrain, setShowTrain] = useState(false);
  const [modalError, setModalError] = useState<string | null>(null);
  const [verifyMap, setVerifyMap] = useState<Record<string, ArtifactVerifyResult>>({});
  const [actionTarget, setActionTarget] = useState<{
    kind: "promote" | "rollback";
    version: ModelVersionItem;
  } | null>(null);
  const [actionReason, setActionReason] = useState("");

  // Upload form state
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadName, setUploadName] = useState("");
  const [uploadTask, setUploadTask] = useState("binary_classification");
  const [uploadTarget, setUploadTarget] = useState("");
  const [uploadEntity, setUploadEntity] = useState("");
  const [uploadTimestamp, setUploadTimestamp] = useState("");
  const [uploadSensitive, setUploadSensitive] = useState("");

  // Train form state
  const [trainDatasetId, setTrainDatasetId] = useState("");
  const [trainModelName, setTrainModelName] = useState("");
  const [trainAlgo, setTrainAlgo] = useState("");
  const [trainSeed, setTrainSeed] = useState(42);
  const [trainNotes, setTrainNotes] = useState("");

  const { data: benchmarksData } = useBenchmarks();
  const { data: algorithmsData } = useAlgorithms();
  const { data: datasets, isLoading: loadingDatasets } = useDatasets();
  const { data: models, isLoading: loadingModels, error: modelsError } = useModels();

  const effectiveModelId = selectedModelId ?? models?.[0]?.id ?? null;
  const { data: detail, isLoading: loadingDetail } = useModelDetail(effectiveModelId);
  const { data: deployments } = useDeployments(effectiveModelId);

  const seedMutation = useSeedBenchmarks();
  const uploadMutation = useUploadDataset();
  const trainMutation = useTrainModel();
  const promoteMutation = usePromoteVersion();
  const rollbackMutation = useRollbackModel();
  const verifyMutation = useVerifyArtifact();

  useEffect(() => {
    if (!selectedModelId && models && models.length > 0) {
      onSelectModel(models[0].id);
    }
  }, [models, selectedModelId, onSelectModel]);

  useEffect(() => {
    if (!trainDatasetId && datasets && datasets.length > 0) {
      setTrainDatasetId(datasets[0].id);
    }
  }, [datasets, trainDatasetId]);

  const selectedTrainDataset = useMemo(
    () => datasets?.find((d) => d.id === trainDatasetId) ?? null,
    [datasets, trainDatasetId]
  );

  const compatibleAlgos = useMemo(() => {
    const all = algorithmsData?.algorithms ?? [];
    if (!selectedTrainDataset) return all;
    const family =
      selectedTrainDataset.task_type === "regression" ? "regression" : "classification";
    return all.filter((a) => a.task_family === family);
  }, [algorithmsData, selectedTrainDataset]);

  useEffect(() => {
    if (compatibleAlgos.length > 0 && !compatibleAlgos.some((a) => a.key === trainAlgo)) {
      setTrainAlgo(compatibleAlgos[0].key);
    }
  }, [compatibleAlgos, trainAlgo]);

  const handleSeedAll = () => {
    setBanner(null);
    seedMutation.mutate(
      {
        keys: ["credit_default", "adult_income", "california_housing"],
        train_baselines: true,
      },
      {
        onSuccess: () => {
          setBanner({
            kind: "ok",
            text: "Verified benchmarks seeded (Credit Default, Adult Income, California Housing) with baseline MLflow models registered.",
          });
        },
        onError: (err) => {
          setBanner({ kind: "err", text: err instanceof Error ? err.message : "Seeding failed." });
        },
      }
    );
  };

  const handleUploadSubmit = (e: FormEvent) => {
    e.preventDefault();
    setModalError(null);
    if (!uploadFile) {
      setModalError("Please choose a .csv file to upload.");
      return;
    }
    const fd = new FormData();
    fd.append("file", uploadFile);
    fd.append("name", uploadName);
    fd.append("task_type", uploadTask);
    fd.append("target_column", uploadTarget);
    fd.append("entity_column", uploadEntity);
    fd.append("timestamp_column", uploadTimestamp);
    fd.append("sensitive_columns", uploadSensitive);

    uploadMutation.mutate(fd, {
      onSuccess: (ds) => {
        setShowUpload(false);
        setModalError(null);
        setUploadFile(null);
        setUploadName("");
        setUploadTarget("");
        setUploadEntity("");
        setUploadTimestamp("");
        setUploadSensitive("");
        setTrainDatasetId(ds.id);
        setActiveTab("datasets");
        setBanner({
          kind: "ok",
          text: `Dataset "${ds.name}" ingested (${ds.row_count_dedup} rows, ${ds.duplicates_removed} duplicates removed, split: ${ds.split_strategy}).`,
        });
      },
      onError: (err) => {
        setModalError(err instanceof Error ? err.message : "Upload failed.");
      },
    });
  };

  const handleTrainSubmit = (e: FormEvent) => {
    e.preventDefault();
    setModalError(null);
    if (!trainDatasetId || !trainAlgo || !trainModelName.trim()) {
      setModalError("Please fill dataset, model name, and algorithm.");
      return;
    }
    trainMutation.mutate(
      {
        dataset_id: trainDatasetId,
        model_name: trainModelName.trim(),
        algorithm: trainAlgo,
        random_seed: Number(trainSeed) || 42,
        notes: trainNotes,
        auto_promote_first: true,
      },
      {
        onSuccess: (ver) => {
          setShowTrain(false);
          setModalError(null);
          setTrainNotes("");
          onSelectModel(ver.model_id);
          setActiveTab("models");
          setBanner({
            kind: "ok",
            text: `Registered v${ver.version_number} (MLflow #${ver.mlflow_version}, ${ver.serialization_format}) using leak-free split and SHA-256 verification.`,
          });
        },
        onError: (err) => {
          setModalError(err instanceof Error ? err.message : "Training failed.");
        },
      }
    );
  };

  const handleVerify = (modelId: string, versionId: string) => {
    verifyMutation.mutate(
      { modelId, versionId },
      {
        onSuccess: (res) => {
          setVerifyMap((prev) => ({ ...prev, [versionId]: res }));
          setBanner({
            kind: res.valid ? "ok" : "err",
            text: res.reason,
          });
        },
        onError: (err) => {
          setBanner({
            kind: "err",
            text: err instanceof Error ? err.message : "Verification request failed.",
          });
        },
      }
    );
  };

  const handleConfirmAction = () => {
    if (!actionTarget || !effectiveModelId || actionReason.trim().length < 3) return;
    setModalError(null);
    const onDone = (label: string) => {
      setBanner({ kind: "ok", text: label });
      setActionTarget(null);
      setActionReason("");
      setModalError(null);
    };
    const onErr = (err: unknown) => {
      setModalError(err instanceof Error ? err.message : "Action failed.");
    };

    if (actionTarget.kind === "promote") {
      promoteMutation.mutate(
        {
          modelId: effectiveModelId,
          versionId: actionTarget.version.id,
          reason: actionReason.trim(),
        },
        {
          onSuccess: () => onDone(`Promoted v${actionTarget.version.version_number} to @champion.`),
          onError: onErr,
        }
      );
    } else {
      rollbackMutation.mutate(
        {
          modelId: effectiveModelId,
          targetVersionId: actionTarget.version.id,
          reason: actionReason.trim(),
        },
        {
          onSuccess: () =>
            onDone(`Rolled back active @champion to immutable v${actionTarget.version.version_number}.`),
          onError: onErr,
        }
      );
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="font-mono text-xs font-semibold uppercase tracking-wider text-brand-600">
            Module 02 · MLflow 3 + skops Safe Registry
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-navy-950">
            Model Registry
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Manage verified datasets, leak-free training runs, immutable version history, artifact
            checksums, and approval-gated rollback.
          </p>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleSeedAll}
            disabled={seedMutation.isPending}
            className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-xl border border-brand-200 bg-brand-50 px-3.5 py-2 text-xs font-semibold text-brand-700 hover:bg-brand-100 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {seedMutation.isPending ? "Seeding..." : "Seed 3 Benchmarks"}
          </button>
          <button
            type="button"
            onClick={() => {
              setModalError(null);
              setShowUpload(true);
            }}
            className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-navy-900 hover:bg-slate-50"
          >
            <Upload className="h-3.5 w-3.5 text-brand-600" />
            Upload CSV
          </button>
          <button
            type="button"
            onClick={() => {
              setModalError(null);
              if (detail) {
                setTrainDatasetId(detail.dataset_id);
                setTrainModelName(detail.name);
              }
              setShowTrain(true);
            }}
            className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-xl bg-brand-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-brand-700"
          >
            <Play className="h-3.5 w-3.5" />
            Train &amp; Register
          </button>
        </div>
      </div>

      {/* Feedback Banner */}
      {banner ? (
        <div
          className={`flex items-start justify-between gap-3 rounded-xl border px-4 py-3 text-sm ${
            banner.kind === "ok"
              ? "border-emerald-200 bg-emerald-50 text-emerald-900"
              : "border-red-200 bg-red-50 text-red-900"
          }`}
        >
          <span className="flex items-start gap-2">
            {banner.kind === "ok" ? (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
            ) : (
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
            )}
            <span>
              {banner.text}
              {banner.kind === "ok" && (models?.length ?? 0) > 0 ? (
                <>
                  {" "}
                  <Link
                    to="/monitoring"
                    className="ml-1 inline-flex items-center gap-1 font-semibold text-brand-700 underline hover:text-brand-800"
                  >
                    Next: Live Monitoring →
                  </Link>
                </>
              ) : null}
            </span>
          </span>
          <button
            type="button"
            onClick={() => setBanner(null)}
            className="text-slate-500 hover:text-navy-900"
            aria-label="Dismiss notification"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      ) : null}

      {/* Tabs */}
      <div className="flex max-w-full gap-1 overflow-x-auto rounded-xl border border-slate-200 bg-white p-1 w-fit">
        {[
          { key: "models" as TabKey, label: `Models (${models?.length ?? 0})`, icon: GitBranch },
          { key: "datasets" as TabKey, label: `Datasets (${datasets?.length ?? 0})`, icon: Database },
          {
            key: "deployments" as TabKey,
            label: `Lineage (${deployments?.length ?? 0})`,
            icon: History,
          },
        ].map((t) => {
          const Icon = t.icon;
          const active = activeTab === t.key;
          return (
            <button
              key={t.key}
              type="button"
              onClick={() => setActiveTab(t.key)}
              className={`inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
                active
                  ? "bg-navy-950 text-white"
                  : "text-slate-600 hover:bg-slate-100 hover:text-navy-950"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {t.label}
            </button>
          );
        })}
      </div>

      {/* Tab 1: Models & Version History */}
      {activeTab === "models" ? (
        modelsError ? (
          <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">
            Error loading models: {modelsError instanceof Error ? modelsError.message : "Unknown"}
          </div>
        ) : loadingModels ? (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <div className="h-56 animate-pulse rounded-2xl bg-slate-200/70" />
            <div className="h-56 animate-pulse rounded-2xl bg-slate-200/70 lg:col-span-2" />
          </div>
        ) : (models?.length ?? 0) === 0 ? (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center shadow-sm">
            <Database className="mx-auto h-10 w-10 text-brand-400" />
            <h2 className="mt-3 text-base font-semibold text-navy-950">
              Your Model Registry is empty
            </h2>
            <p className="mx-auto mt-1 max-w-lg text-sm text-slate-500">
              Seed the 3 verified benchmark datasets (Credit Default Risk, Adult Census Income, and
              California Housing regression) or upload your own labeled CSV to get started.
            </p>
            <div className="mt-5 grid grid-cols-1 gap-3 text-left sm:grid-cols-3">
              {(benchmarksData?.benchmarks ?? []).map((b) => (
                <div key={b.key} className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs">
                  <p className="font-semibold text-navy-950">{b.name}</p>
                  <p className="mt-1 text-slate-500">{b.task_type.replace("_", " ")}</p>
                  <p className="mt-1 font-mono text-[10px] text-brand-700">{b.license}</p>
                </div>
              ))}
            </div>
            <button
              type="button"
              onClick={handleSeedAll}
              disabled={seedMutation.isPending}
              className="mt-6 inline-flex items-center gap-2 rounded-xl bg-brand-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-brand-700 disabled:opacity-50"
            >
              <Sparkles className="h-4 w-4" />
              {seedMutation.isPending ? "Seeding & Training..." : "Seed 3 Benchmarks & Baselines"}
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Model selector list */}
            <div className="space-y-2.5 lg:col-span-3">
              {(models ?? []).map((m) => {
                const selected = m.id === effectiveModelId;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => onSelectModel(m.id)}
                    className={`w-full rounded-2xl border p-4 text-left transition ${
                      selected
                        ? "border-brand-500 bg-white shadow-md ring-2 ring-brand-100"
                        : "border-slate-200 bg-white hover:border-slate-300"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <p className="text-sm font-semibold text-navy-950">{m.name}</p>
                      <span
                        className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                          m.task_type === "regression"
                            ? "bg-sky-50 text-sky-700 ring-1 ring-sky-200"
                            : "bg-brand-50 text-brand-700 ring-1 ring-brand-100"
                        }`}
                      >
                        {m.task_type === "regression" ? "REG" : "CLF"}
                      </span>
                    </div>
                    <p className="mt-1 text-xs text-slate-500">{m.dataset_name}</p>
                    <div className="mt-3 flex items-center justify-between text-[11px] font-mono text-slate-600">
                      <span>{m.version_count} version(s)</span>
                      <span className="text-emerald-700">
                        {m.active_version ? `@champion v${m.active_version.version_number}` : "No champion"}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Selected model detail & immutable versions */}
            <div className="space-y-5 lg:col-span-9">
              {loadingDetail || !detail ? (
                <div className="h-64 animate-pulse rounded-2xl bg-slate-200/70" />
              ) : (
                <>
                  <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div>
                        <h2 className="text-lg font-semibold text-navy-950">{detail.name}</h2>
                        <p className="mt-0.5 text-xs text-slate-500">
                          {detail.description || detail.dataset_name}
                        </p>
                      </div>
                      <div className="flex flex-wrap gap-2 text-xs">
                        <span className="rounded-full bg-navy-950 px-3 py-1 font-mono text-white">
                          @champion → mlflow #{detail.mlflow_champion_alias_version ?? "none"}
                        </span>
                      </div>
                    </div>

                    {detail.active_version ? (
                      <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2">
                        <div>
                          <p className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                            Validation Split (Tuning / Threshold)
                          </p>
                          <MetricPairs
                            taskType={detail.task_type}
                            metrics={detail.active_version.val_metrics}
                          />
                        </div>
                        <div>
                          <p className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-brand-700">
                            Locked Test (Independent Eval)
                          </p>
                          {Object.keys(detail.active_version.locked_test_metrics).length ? (
                            <MetricPairs
                              taskType={detail.task_type}
                              metrics={detail.active_version.locked_test_metrics}
                            />
                          ) : (
                            <p className="text-xs text-slate-500">Not evaluated on locked test. See the fresh holdout comparison in Recovery.</p>
                          )}
                        </div>
                      </div>
                    ) : null}

                    <div className="mt-4 flex flex-wrap gap-3 border-t border-slate-100 pt-3 text-[11px] text-slate-600">
                      <span>
                        Target: <code className="font-mono font-semibold">{detail.target_column}</code>
                      </span>
                      <span>
                        Protected attrs:{" "}
                        <code className="font-mono font-semibold">
                          {detail.sensitive_columns.length > 0
                            ? detail.sensitive_columns.join(", ")
                            : "none (fairness N/A)"}
                        </code>
                      </span>
                      {detail.active_version?.decision_threshold != null ? (
                        <span>
                          Val-tuned threshold:{" "}
                          <code className="font-mono font-semibold">
                            {detail.active_version.decision_threshold.toFixed(4)}
                          </code>
                        </span>
                      ) : null}
                    </div>
                  </div>

                  {/* Immutable Version History Table */}
                  <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                    <h3 className="text-sm font-semibold text-navy-950">
                      Immutable Version History ({detail.versions.length})
                    </h3>
                    <p className="mt-0.5 text-xs text-slate-500">
                      Every version stays permanently addressable by MLflow version number and
                      verified SHA-256 checksum (no reliance on a single mutable @archived alias).
                    </p>

                    <div className="mt-4 overflow-x-auto">
                      <table className="w-full table-auto text-left text-xs">
                        <thead>
                          <tr className="border-b border-slate-200 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                            <th className="py-2 pr-2">Ver</th>
                            <th className="py-2 pr-2">Algorithm</th>
                            <th className="py-2 pr-2">Locked Test</th>
                            <th className="py-2 pr-2">Artifact</th>
                            <th className="py-2 pr-2">Status</th>
                            <th className="py-2 text-right">Actions</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {detail.versions.map((v) => {
                            const vr = verifyMap[v.id];
                            const primary =
                              Object.keys(v.locked_test_metrics).length === 0
                                ? "Not evaluated (fresh holdout)"
                                : detail.task_type === "regression"
                                ? `R² ${fmt(v.locked_test_metrics.r2, 3)} / RMSE ${fmt(v.locked_test_metrics.rmse, 3)}`
                                : detail.task_type === "binary_classification"
                                  ? `AUC ${fmt(v.locked_test_metrics.roc_auc, 3)} / F1 ${fmt(v.locked_test_metrics.f1, 3)}`
                                  : `Acc ${fmt(v.locked_test_metrics.accuracy, 3)} / F1 ${fmt(v.locked_test_metrics.f1_macro, 3)}`;
                            return (
                              <tr key={v.id} className="hover:bg-slate-50">
                                <td className="whitespace-nowrap py-2.5 pr-2 font-mono font-semibold text-navy-950">
                                  v{v.version_number}
                                  <span className="block text-[10px] font-normal text-slate-500">
                                    #{v.mlflow_version}
                                  </span>
                                </td>
                                <td className="py-2.5 pr-2 text-slate-800">{v.algorithm}</td>
                                <td className="whitespace-nowrap py-2.5 pr-2 font-mono text-[11px] text-navy-900">
                                  {primary}
                                </td>
                                <td className="whitespace-nowrap py-2.5 pr-2">
                                  <span className="inline-flex rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-navy-900">
                                    {v.serialization_format}
                                  </span>
                                  <span className="block font-mono text-[10px] text-slate-500">
                                    {v.artifact_sha256.slice(0, 10)}…
                                  </span>
                                  {vr ? (
                                    <span
                                      className={`block text-[10px] font-semibold ${
                                        vr.valid ? "text-emerald-700" : "text-red-700"
                                      }`}
                                    >
                                      {vr.valid ? "✓ OK" : "✕ Fail"}
                                    </span>
                                  ) : null}
                                </td>
                                <td className="whitespace-nowrap py-2.5 pr-2">
                                  <span
                                    className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                                      v.is_active_champion
                                        ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                                        : v.lifecycle_status === "superseded"
                                          ? "bg-slate-100 text-slate-600"
                                          : "bg-brand-50 text-brand-700 ring-1 ring-brand-100"
                                    }`}
                                  >
                                    {v.lifecycle_status}
                                  </span>
                                </td>
                                <td className="whitespace-nowrap py-2.5 text-right">
                                  <div className="inline-flex items-center gap-1">
                                    <button
                                      type="button"
                                      onClick={() => handleVerify(detail.id, v.id)}
                                      disabled={verifyMutation.isPending}
                                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-navy-900 hover:bg-slate-50"
                                    >
                                      <ShieldCheck className="h-3 w-3 text-brand-600" />
                                      Verify
                                    </button>
                                    {!v.is_active_champion ? (
                                      <button
                                        type="button"
                                        onClick={() => {
                                          setModalError(null);
                                          setActionReason("");
                                          setActionTarget({
                                            kind:
                                              v.lifecycle_status === "superseded"
                                                ? "rollback"
                                                : "promote",
                                            version: v,
                                          });
                                        }}
                                        className="inline-flex items-center gap-1 rounded-lg bg-navy-950 px-2 py-1 text-[11px] font-semibold text-white hover:bg-brand-600"
                                      >
                                        <RotateCcw className="h-3 w-3" />
                                        {v.lifecycle_status === "superseded"
                                          ? "Rollback"
                                          : "Promote"}
                                      </button>
                                    ) : null}
                                  </div>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        )
      ) : null}

      {/* Tab 2: Datasets & Splits */}
      {activeTab === "datasets" ? (
        loadingDatasets ? (
          <div className="h-48 animate-pulse rounded-2xl bg-slate-200/70" />
        ) : (datasets?.length ?? 0) === 0 ? (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-500">
            No datasets ingested yet. Click <strong>Seed 3 Benchmarks</strong> or{" "}
            <strong>Upload CSV</strong>.
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            {(datasets ?? []).map((ds) => {
              const split = ds.split_summary;
              const quality = ds.quality_profile;
              const leakWarnings = Array.isArray(quality.leakage_warnings)
                ? (quality.leakage_warnings as string[])
                : [];
              return (
                <div
                  key={ds.id}
                  className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h3 className="text-base font-semibold text-navy-950">{ds.name}</h3>
                      <p className="mt-0.5 text-xs text-slate-500">{ds.source_reference}</p>
                    </div>
                    <span className="shrink-0 rounded-full bg-brand-50 px-2.5 py-0.5 text-[11px] font-semibold text-brand-700 ring-1 ring-brand-100">
                      {ds.task_type.replace("_", " ")}
                    </span>
                  </div>

                  <div className="mt-3 flex flex-wrap gap-2 text-[11px]">
                    <span className="rounded bg-slate-100 px-2 py-0.5 font-medium text-slate-700">
                      License: {ds.license}
                    </span>
                    <span className="rounded bg-navy-950 px-2 py-0.5 font-mono text-white">
                      {ds.split_strategy}
                    </span>
                    <span className="rounded bg-emerald-50 px-2 py-0.5 font-medium text-emerald-700 ring-1 ring-emerald-200">
                      {ds.row_count_dedup.toLocaleString()} rows ({ds.duplicates_removed} deduped)
                    </span>
                  </div>

                  <div className="mt-4 grid grid-cols-4 gap-2 text-center font-mono text-xs">
                    {[
                      ["Train", split.train_rows],
                      ["Val", split.val_rows],
                      ["Locked Test", split.locked_test_rows],
                      ["Monitor Pool", split.monitoring_pool_rows],
                    ].map(([label, count]) => (
                      <div key={String(label)} className="rounded-lg bg-slate-50 p-2 ring-1 ring-slate-200">
                        <p className="font-sans text-[10px] font-semibold uppercase text-slate-500">
                          {String(label)}
                        </p>
                        <p className="mt-0.5 font-semibold text-navy-950">
                          {typeof count === "number" ? count.toLocaleString() : "—"}
                        </p>
                      </div>
                    ))}
                  </div>

                  <p className="mt-3 font-mono text-[10px] text-slate-500">
                    Raw SHA-256: {ds.raw_sha256.slice(0, 16)}… · Schema: {ds.schema_hash.slice(0, 12)}…
                  </p>

                  {leakWarnings.length > 0 ? (
                    <div className="mt-3 rounded-lg bg-amber-50 p-2.5 text-xs text-amber-900 ring-1 ring-amber-200">
                      {leakWarnings.join(" ")}
                    </div>
                  ) : null}
                </div>
              );
            })}
          </div>
        )
      ) : null}

      {/* Tab 3: Append-only Deployment Lineage */}
      {activeTab === "deployments" ? (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h3 className="text-sm font-semibold text-navy-950">
            Append-Only Deployment &amp; Rollback Lineage
          </h3>
          {(deployments?.length ?? 0) === 0 ? (
            <p className="mt-3 text-sm text-slate-500">No deployment events recorded yet.</p>
          ) : (
            <div className="mt-4 overflow-x-auto">
              <table className="w-full min-w-[640px] text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 font-semibold uppercase tracking-wide text-slate-500">
                    <th className="py-2 pr-3">Event</th>
                    <th className="py-2 pr-3">MLflow Ver</th>
                    <th className="py-2 pr-3">Actor</th>
                    <th className="py-2 pr-3">Reason</th>
                    <th className="py-2">Timestamp</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {(deployments ?? []).map((ev) => (
                    <tr key={ev.id}>
                      <td className="py-2.5 pr-3">
                        <span
                          className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                            ev.event_type === "rollback"
                              ? "bg-amber-50 text-amber-800 ring-1 ring-amber-200"
                              : "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                          }`}
                        >
                          {ev.event_type}
                        </span>
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-navy-950">
                        #{ev.to_mlflow_version}
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-slate-600">{ev.actor}</td>
                      <td className="py-2.5 pr-3 text-slate-700">{ev.reason}</td>
                      <td className="py-2.5 font-mono text-slate-500">
                        {new Date(ev.created_at).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      ) : null}

      {/* Upload CSV Modal */}
      {showUpload ? (
        <div className="fixed inset-0 !mt-0 z-50 flex items-center justify-center bg-navy-950/60 p-4 backdrop-blur-sm">
          <form
            onSubmit={handleUploadSubmit}
            className="w-full max-w-lg rounded-2xl bg-white p-6 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <h2 className="text-lg font-semibold text-navy-950">Upload CSV Dataset</h2>
              <button type="button" onClick={() => setShowUpload(false)} className="text-slate-400 hover:text-navy-900">
                <X className="h-5 w-5" />
              </button>
            </div>
            <p className="mt-1 text-xs text-slate-500">
              Deduplicated pre-split with optional entity-grouped or chronological temporal splits.
            </p>
            {modalError ? (
              <div className="mt-3 flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-900">
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-red-600" />
                <span>{modalError}</span>
              </div>
            ) : null}
            <div className="mt-4 space-y-3 text-xs">
              <div>
                <label className="font-semibold text-navy-900">CSV File (max 20 MB)</label>
                <input
                  type="file"
                  accept=".csv"
                  required
                  onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
                  className="mt-1 w-full rounded-lg border border-slate-300 p-2"
                />
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="font-semibold text-navy-900">Dataset Name</label>
                  <input
                    type="text"
                    required
                    value={uploadName}
                    onChange={(e) => setUploadName(e.target.value)}
                    placeholder="e.g. Q4 Churn Sample"
                    className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2"
                  />
                </div>
                <div>
                  <label className="font-semibold text-navy-900">Task Type</label>
                  <select
                    value={uploadTask}
                    onChange={(e) => setUploadTask(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2"
                  >
                    <option value="binary_classification">Binary Classification</option>
                    <option value="multiclass_classification">Multiclass Classification</option>
                    <option value="regression">Regression</option>
                  </select>
                </div>
              </div>
              <div>
                <label className="font-semibold text-navy-900">Target Column</label>
                <input
                  type="text"
                  required
                  value={uploadTarget}
                  onChange={(e) => setUploadTarget(e.target.value)}
                  placeholder="Exact CSV header name"
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2"
                />
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="font-semibold text-navy-900">Entity Column (Optional)</label>
                  <input
                    type="text"
                    value={uploadEntity}
                    onChange={(e) => setUploadEntity(e.target.value)}
                    placeholder="Prevents entity leakage"
                    className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2"
                  />
                </div>
                <div>
                  <label className="font-semibold text-navy-900">Timestamp Column (Optional)</label>
                  <input
                    type="text"
                    value={uploadTimestamp}
                    onChange={(e) => setUploadTimestamp(e.target.value)}
                    placeholder="Enables temporal split"
                    className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2"
                  />
                </div>
              </div>
              <div>
                <label className="font-semibold text-navy-900">
                  Sensitive Attributes (Optional, comma-separated)
                </label>
                <input
                  type="text"
                  value={uploadSensitive}
                  onChange={(e) => setUploadSensitive(e.target.value)}
                  placeholder="e.g. sex, age_group"
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2"
                />
              </div>
            </div>
            <div className="mt-6 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowUpload(false)}
                className="rounded-xl border border-slate-200 px-4 py-2 text-xs font-medium text-slate-700"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={uploadMutation.isPending}
                className="rounded-xl bg-brand-600 px-4 py-2 text-xs font-semibold text-white hover:bg-brand-700 disabled:opacity-50"
              >
                {uploadMutation.isPending ? "Validating & Splitting..." : "Upload & Validate"}
              </button>
            </div>
          </form>
        </div>
      ) : null}

      {/* Train Model Modal */}
      {showTrain ? (
        <div className="fixed inset-0 !mt-0 z-50 flex items-center justify-center bg-navy-950/60 p-4 backdrop-blur-sm">
          <form
            onSubmit={handleTrainSubmit}
            className="w-full max-w-lg rounded-2xl bg-white p-6 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <h2 className="text-lg font-semibold text-navy-950">Train &amp; Register Model</h2>
              <button type="button" onClick={() => setShowTrain(false)} className="text-slate-400 hover:text-navy-900">
                <X className="h-5 w-5" />
              </button>
            </div>
            <p className="mt-1 text-xs text-slate-500">
              Preprocessing fits strictly on train_set; thresholds tune on val_set; final metrics
              report once on locked_test_set.
            </p>
            {modalError ? (
              <div className="mt-3 flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-900">
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-red-600" />
                <span>{modalError}</span>
              </div>
            ) : null}
            <div className="mt-4 space-y-3 text-xs">
              <div>
                <label className="font-semibold text-navy-900">Dataset</label>
                <select
                  value={trainDatasetId}
                  onChange={(e) => setTrainDatasetId(e.target.value)}
                  required
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2"
                >
                  {(datasets ?? []).map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.task_type.replace("_", " ")})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="font-semibold text-navy-900">
                  Model Name (reuse existing name to register a new version)
                </label>
                <input
                  type="text"
                  required
                  value={trainModelName}
                  onChange={(e) => setTrainModelName(e.target.value)}
                  placeholder="e.g. Credit Default Risk Baseline"
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2"
                />
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="font-semibold text-navy-900">Algorithm (skops safe)</label>
                  <select
                    value={trainAlgo}
                    onChange={(e) => setTrainAlgo(e.target.value)}
                    required
                    className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2"
                  >
                    {compatibleAlgos.map((a) => (
                      <option key={a.key} value={a.key}>
                        {a.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="font-semibold text-navy-900">Random Seed</label>
                  <input
                    type="number"
                    value={trainSeed}
                    onChange={(e) => setTrainSeed(Number(e.target.value))}
                    className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono"
                  />
                </div>
              </div>
              <div>
                <label className="font-semibold text-navy-900">Notes (Optional)</label>
                <input
                  type="text"
                  value={trainNotes}
                  onChange={(e) => setTrainNotes(e.target.value)}
                  placeholder="Candidate rationale"
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2"
                />
              </div>
            </div>
            <div className="mt-6 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowTrain(false)}
                className="rounded-xl border border-slate-200 px-4 py-2 text-xs font-medium text-slate-700"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={trainMutation.isPending || (datasets?.length ?? 0) === 0}
                className="rounded-xl bg-brand-600 px-4 py-2 text-xs font-semibold text-white hover:bg-brand-700 disabled:opacity-50"
              >
                {trainMutation.isPending ? "Training & Logging..." : "Train & Register"}
              </button>
            </div>
          </form>
        </div>
      ) : null}

      {/* Promote / Rollback Confirmation Modal */}
      {actionTarget ? (
        <div className="fixed inset-0 !mt-0 z-50 flex items-center justify-center bg-navy-950/60 p-4 backdrop-blur-sm">
          <div className="w-full max-w-md rounded-2xl bg-white p-6 shadow-2xl">
            <h2 className="text-lg font-semibold text-navy-950">
              Confirm {actionTarget.kind === "rollback" ? "Rollback" : "Promotion"} to v
              {actionTarget.version.version_number}
            </h2>
            <p className="mt-1 text-xs text-slate-600">
              ModelGuard will verify the artifact SHA-256 digest and{" "}
              <code className="font-mono">skops</code> allowlist before moving the{" "}
              <code className="font-mono">@champion</code> pointer and appending an immutable audit
              event.
            </p>
            {modalError ? (
              <div className="mt-3 flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-900">
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-red-600" />
                <span>{modalError}</span>
              </div>
            ) : null}
            <textarea
              rows={3}
              required
              value={actionReason}
              onChange={(e) => setActionReason(e.target.value)}
              placeholder="Required reason for audit log (min 3 characters)..."
              className="mt-4 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
            />
            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setActionTarget(null)}
                className="rounded-xl border border-slate-200 px-4 py-2 text-xs font-medium text-slate-700"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleConfirmAction}
                disabled={
                  actionReason.trim().length < 3 ||
                  promoteMutation.isPending ||
                  rollbackMutation.isPending
                }
                className="rounded-xl bg-navy-950 px-4 py-2 text-xs font-semibold text-white hover:bg-brand-600 disabled:opacity-50"
              >
                {actionTarget.kind === "rollback" ? "Confirm Rollback" : "Confirm Promote"}
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
