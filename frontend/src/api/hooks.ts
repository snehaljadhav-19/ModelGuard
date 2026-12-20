import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { z } from "zod";
import {
  apiRequest,
  type AlgorithmOption,
  type ArtifactVerifyResult,
  type BenchmarkSpec,
  DatasetSchema,
  DeploymentEventSchema,
  type DiagnosisItem,
  type DiagnosisQAResult,
  type DriftRunDetail,
  type DriftRunSummary,
  type LabelAttachResponse,
  type LabelRevisionItem,
  type LocalShapResult,
  ModelDetailSchema,
  ModelSummarySchema,
  ModelVersionSchema,
  type MonitoringSummary,
  type OverviewSummary,
  type PredictionLogItem,
  type RecommendationItem,
  type RecoveryEligibility,
  type ReliabilityRunItem,
  type ReplayResponse,
  type ReportItem,
  type RetrainingJobItem,
  type ShapRunItem,
  SystemStatusSchema,
  type ThresholdEvalResult,
  type TimelineEventItem,
} from "./client";

export function useSystemStatus() {
  return useQuery({
    queryKey: ["system-status"],
    queryFn: () => apiRequest("/system/status", {}, SystemStatusSchema),
    staleTime: 30_000,
    retry: 1,
  });
}

export function useOverviewSummary() {
  return useQuery({
    queryKey: ["overview-summary"],
    queryFn: () => apiRequest<OverviewSummary>("/overview/summary"),
    staleTime: 10_000,
  });
}

export function useBenchmarks() {
  return useQuery({
    queryKey: ["benchmarks"],
    queryFn: () => apiRequest<{ benchmarks: BenchmarkSpec[] }>("/datasets/benchmarks"),
    staleTime: 60_000,
  });
}

export function useAlgorithms() {
  return useQuery({
    queryKey: ["algorithms"],
    queryFn: () => apiRequest<{ algorithms: AlgorithmOption[] }>("/algorithms"),
    staleTime: 60_000,
  });
}

export function useDatasets() {
  return useQuery({
    queryKey: ["datasets"],
    queryFn: () => apiRequest("/datasets", {}, z.array(DatasetSchema)),
  });
}

export function useModels() {
  return useQuery({
    queryKey: ["models"],
    queryFn: () => apiRequest("/models", {}, z.array(ModelSummarySchema)),
  });
}

export function useModelDetail(modelId: string | null) {
  return useQuery({
    queryKey: ["model-detail", modelId],
    queryFn: () => apiRequest(`/models/${modelId}`, {}, ModelDetailSchema),
    enabled: Boolean(modelId),
  });
}

export function useDeployments(modelId: string | null) {
  return useQuery({
    queryKey: ["deployments", modelId],
    queryFn: () => {
      const qs = modelId ? `?model_id=${encodeURIComponent(modelId)}` : "";
      return apiRequest(`/deployments${qs}`, {}, z.array(DeploymentEventSchema));
    },
  });
}

export function useSeedBenchmarks() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (payload: {
      keys: Array<"credit_default" | "adult_income" | "california_housing">;
      train_baselines: boolean;
    }) =>
      apiRequest("/datasets/seed-benchmarks", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["datasets"] });
      qc.invalidateQueries({ queryKey: ["models"] });
      qc.invalidateQueries({ queryKey: ["overview-summary"] });
      qc.invalidateQueries({ queryKey: ["deployments"] });
    },
  });
}

export function useUploadDataset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (formData: FormData) =>
      apiRequest(
        "/datasets/upload",
        {
          method: "POST",
          body: formData,
        },
        DatasetSchema
      ),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["datasets"] });
      qc.invalidateQueries({ queryKey: ["overview-summary"] });
    },
  });
}

export function useTrainModel() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (payload: {
      dataset_id: string;
      model_name: string;
      algorithm: string;
      description?: string;
      hyperparams?: Record<string, unknown>;
      random_seed?: number;
      auto_promote_first?: boolean;
      notes?: string;
    }) =>
      apiRequest(
        "/models/train",
        {
          method: "POST",
          body: JSON.stringify(payload),
        },
        ModelVersionSchema
      ),
    onSuccess: (_data, vars) => {
      qc.invalidateQueries({ queryKey: ["models"] });
      qc.invalidateQueries({ queryKey: ["overview-summary"] });
      qc.invalidateQueries({ queryKey: ["deployments"] });
      qc.invalidateQueries({ queryKey: ["model-detail"] });
      qc.invalidateQueries({ queryKey: ["datasets", vars.dataset_id] });
    },
  });
}

export function usePromoteVersion() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      modelId,
      versionId,
      reason,
    }: {
      modelId: string;
      versionId: string;
      reason: string;
    }) =>
      apiRequest(`/models/${modelId}/versions/${versionId}/promote`, {
        method: "POST",
        body: JSON.stringify({ reason }),
      }),
    onSuccess: (_data, vars) => {
      qc.invalidateQueries({ queryKey: ["models"] });
      qc.invalidateQueries({ queryKey: ["model-detail", vars.modelId] });
      qc.invalidateQueries({ queryKey: ["deployments"] });
      qc.invalidateQueries({ queryKey: ["overview-summary"] });
    },
  });
}

export function useRollbackModel() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      modelId,
      targetVersionId,
      reason,
    }: {
      modelId: string;
      targetVersionId: string;
      reason: string;
    }) =>
      apiRequest(`/models/${modelId}/rollback`, {
        method: "POST",
        body: JSON.stringify({ target_version_id: targetVersionId, reason }),
      }),
    onSuccess: (_data, vars) => {
      qc.invalidateQueries({ queryKey: ["models"] });
      qc.invalidateQueries({ queryKey: ["model-detail", vars.modelId] });
      qc.invalidateQueries({ queryKey: ["deployments"] });
      qc.invalidateQueries({ queryKey: ["overview-summary"] });
    },
  });
}

export function useVerifyArtifact() {
  return useMutation({
    mutationFn: ({ modelId, versionId }: { modelId: string; versionId: string }) =>
      apiRequest<ArtifactVerifyResult>(`/models/${modelId}/versions/${versionId}/verify`, {
        method: "POST",
      }),
  });
}

export function useMonitoringSummary(
  modelId: string | null,
  versionId: string | null,
  sourceType: string
) {
  return useQuery({
    queryKey: ["monitoring-summary", modelId, versionId, sourceType],
    queryFn: () => {
      const qs = new URLSearchParams();
      if (versionId) qs.set("model_version_id", versionId);
      if (sourceType && sourceType !== "all") qs.set("source_type", sourceType);
      const q = qs.toString() ? `?${qs.toString()}` : "";
      return apiRequest<MonitoringSummary>(`/models/${modelId}/monitoring/summary${q}`);
    },
    enabled: Boolean(modelId),
  });
}

export function usePredictionLogs(
  modelId: string | null,
  versionId: string | null,
  sourceType: string
) {
  return useQuery({
    queryKey: ["monitoring-predictions", modelId, versionId, sourceType],
    queryFn: () => {
      const qs = new URLSearchParams({ limit: "40" });
      if (versionId) qs.set("model_version_id", versionId);
      if (sourceType && sourceType !== "all") qs.set("source_type", sourceType);
      return apiRequest<PredictionLogItem[]>(
        `/models/${modelId}/monitoring/predictions?${qs.toString()}`
      );
    },
    enabled: Boolean(modelId),
  });
}

export function useLabelRevisions(modelId: string | null) {
  return useQuery({
    queryKey: ["monitoring-label-revisions", modelId],
    queryFn: () =>
      apiRequest<LabelRevisionItem[]>(`/models/${modelId}/monitoring/label-revisions?limit=30`),
    enabled: Boolean(modelId),
  });
}

export function useSinglePredict() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      modelId,
      features,
      sourceType,
      modelVersionId,
    }: {
      modelId: string;
      features: Record<string, unknown>;
      sourceType: "production" | "benchmark_replay" | "simulated_drift";
      modelVersionId?: string | null;
    }) =>
      apiRequest<{ prediction: PredictionLogItem }>(`/models/${modelId}/predict`, {
        method: "POST",
        body: JSON.stringify({
          features,
          source_type: sourceType,
          model_version_id: modelVersionId || null,
        }),
      }),
    onSuccess: (_d, vars) => {
      qc.invalidateQueries({ queryKey: ["monitoring-summary", vars.modelId] });
      qc.invalidateQueries({ queryKey: ["monitoring-predictions", vars.modelId] });
    },
  });
}

export function useUploadPredictionBatch() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ modelId, formData }: { modelId: string; formData: FormData }) =>
      apiRequest<{ batch: Record<string, unknown> }>(`/models/${modelId}/batches/upload`, {
        method: "POST",
        body: formData,
      }),
    onSuccess: (_d, vars) => {
      qc.invalidateQueries({ queryKey: ["monitoring-summary", vars.modelId] });
      qc.invalidateQueries({ queryKey: ["monitoring-predictions", vars.modelId] });
    },
  });
}

export function useControlledReplay() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      modelId,
      payload,
    }: {
      modelId: string;
      payload: {
        sample_size: number;
        severity: "none" | "mild" | "moderate" | "severe";
        shift_types: Array<"numeric_shift" | "missingness_spike" | "unseen_category">;
        attach_benchmark_labels: boolean;
        random_seed: number;
        model_version_id?: string | null;
      };
    }) =>
      apiRequest<ReplayResponse>(`/models/${modelId}/batches/replay`, {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    onSuccess: (_d, vars) => {
      qc.invalidateQueries({ queryKey: ["monitoring-summary", vars.modelId] });
      qc.invalidateQueries({ queryKey: ["monitoring-predictions", vars.modelId] });
      qc.invalidateQueries({ queryKey: ["monitoring-label-revisions", vars.modelId] });
    },
  });
}

export function useAttachLabels() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      modelId,
      payload,
    }: {
      modelId: string;
      payload: {
        labels: Array<{ prediction_id: string; true_label: string; label_source?: string }>;
        allow_correction: boolean;
        reason: string;
      };
    }) =>
      apiRequest<LabelAttachResponse>(`/models/${modelId}/labels`, {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    onSuccess: (_d, vars) => {
      qc.invalidateQueries({ queryKey: ["monitoring-summary", vars.modelId] });
      qc.invalidateQueries({ queryKey: ["monitoring-predictions", vars.modelId] });
      qc.invalidateQueries({ queryKey: ["monitoring-label-revisions", vars.modelId] });
    },
  });
}

export function useDriftRuns(
  modelId: string | null,
  versionId: string | null,
  sourceType: string
) {
  return useQuery({
    queryKey: ["drift-runs", modelId, versionId, sourceType],
    queryFn: () => {
      const qs = new URLSearchParams();
      if (versionId) qs.set("model_version_id", versionId);
      if (sourceType && sourceType !== "all") qs.set("source_type", sourceType);
      const q = qs.toString() ? `?${qs.toString()}` : "";
      return apiRequest<DriftRunSummary[]>(`/models/${modelId}/drift/runs${q}`);
    },
    enabled: Boolean(modelId),
  });
}

export function useDriftRunDetail(runId: string | null) {
  return useQuery({
    queryKey: ["drift-run-detail", runId],
    queryFn: () => apiRequest<DriftRunDetail>(`/drift/runs/${runId}`),
    enabled: Boolean(runId),
  });
}

export function useRunDriftCheck() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      modelId,
      payload,
    }: {
      modelId: string;
      payload: {
        model_version_id?: string | null;
        source_type: "all" | "production" | "benchmark_replay" | "simulated_drift";
        window_label: "all" | "1h" | "24h" | "7d" | "30d";
        generate_evidently: boolean;
        thresholds?: Record<string, number>;
      };
    }) =>
      apiRequest<DriftRunDetail>(`/models/${modelId}/drift/run`, {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    onSuccess: (data, vars) => {
      qc.invalidateQueries({ queryKey: ["drift-runs", vars.modelId] });
      qc.setQueryData(["drift-run-detail", data.id], data);
    },
  });
}

export function useReliabilityRuns(modelId: string | null, versionId: string | null) {
  return useQuery({
    queryKey: ["reliability-runs", modelId, versionId],
    queryFn: () => {
      const qs = versionId ? `?model_version_id=${encodeURIComponent(versionId)}` : "";
      return apiRequest<ReliabilityRunItem[]>(`/models/${modelId}/reliability/runs${qs}`);
    },
    enabled: Boolean(modelId),
  });
}

export function useRunReliability() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      modelId,
      payload,
    }: {
      modelId: string;
      payload: {
        model_version_id?: string | null;
        source_type: "all" | "production" | "benchmark_replay";
        window_label: "all" | "1h" | "24h" | "7d" | "30d";
      };
    }) =>
      apiRequest<ReliabilityRunItem>(`/models/${modelId}/reliability/run`, {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    onSuccess: (_data, vars) => {
      qc.invalidateQueries({ queryKey: ["reliability-runs", vars.modelId] });
    },
  });
}

export function useThresholdEval() {
  return useMutation({
    mutationFn: ({
      modelId,
      threshold,
      modelVersionId,
      sourceType,
    }: {
      modelId: string;
      threshold: number;
      modelVersionId?: string | null;
      sourceType: "all" | "production" | "benchmark_replay";
    }) =>
      apiRequest<ThresholdEvalResult>(`/models/${modelId}/reliability/threshold-eval`, {
        method: "POST",
        body: JSON.stringify({
          threshold,
          model_version_id: modelVersionId || null,
          source_type: sourceType,
        }),
      }),
  });
}

export function useShapRuns(modelId: string | null, versionId: string | null) {
  return useQuery({
    queryKey: ["shap-runs", modelId, versionId],
    queryFn: () => {
      const qs = versionId ? `?model_version_id=${encodeURIComponent(versionId)}` : "";
      return apiRequest<ShapRunItem[]>(`/models/${modelId}/shap/runs${qs}`);
    },
    enabled: Boolean(modelId),
  });
}

export function useRunShap() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      modelId,
      payload,
    }: {
      modelId: string;
      payload: {
        model_version_id?: string | null;
        source_type: "all" | "production" | "benchmark_replay" | "simulated_drift";
        max_eval_rows?: number;
      };
    }) =>
      apiRequest<ShapRunItem>(`/models/${modelId}/shap/run`, {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    onSuccess: (_data, vars) => {
      qc.invalidateQueries({ queryKey: ["shap-runs", vars.modelId] });
    },
  });
}

export function useLocalShap() {
  return useMutation({
    mutationFn: ({ modelId, predictionId }: { modelId: string; predictionId: string }) =>
      apiRequest<LocalShapResult>(`/models/${modelId}/predictions/${predictionId}/shap`, {
        method: "POST",
      }),
  });
}

export function useDiagnoses(modelId: string | null) {
  return useQuery({
    queryKey: ["diagnoses", modelId],
    queryFn: () => apiRequest<DiagnosisItem[]>(`/models/${modelId}/diagnoses?limit=20`),
    enabled: Boolean(modelId),
  });
}

export function useRunDiagnosis() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      modelId,
      payload,
    }: {
      modelId: string;
      payload: {
        model_version_id?: string | null;
        source_type: "all" | "production" | "benchmark_replay" | "simulated_drift";
        window_label: "all" | "1h" | "24h" | "7d" | "30d";
        use_gemini: boolean;
      };
    }) =>
      apiRequest<DiagnosisItem>(`/models/${modelId}/diagnose`, {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    onSuccess: (_data, vars) => {
      qc.invalidateQueries({ queryKey: ["diagnoses", vars.modelId] });
    },
  });
}

export function useUpdateRecommendation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      recommendationId,
      status,
      verificationNote,
    }: {
      modelId: string;
      recommendationId: string;
      status: RecommendationItem["status"];
      verificationNote: string;
    }) =>
      apiRequest<RecommendationItem>(`/recommendations/${recommendationId}`, {
        method: "PATCH",
        body: JSON.stringify({ status, verification_note: verificationNote }),
      }),
    onSuccess: (_data, vars) => {
      qc.invalidateQueries({ queryKey: ["diagnoses", vars.modelId] });
    },
  });
}

export function useAskDiagnosis() {
  return useMutation({
    mutationFn: ({ diagnosisId, question }: { diagnosisId: string; question: string }) =>
      apiRequest<DiagnosisQAResult>(`/diagnoses/${diagnosisId}/ask`, {
        method: "POST",
        body: JSON.stringify({ question }),
      }),
  });
}

export function useRecoveryEligibility(
  modelId: string | null,
  diagnosisId: string | null,
  runSource: "benchmark_recovery" | "production_recovery"
) {
  return useQuery({
    queryKey: ["recovery-eligibility", modelId, diagnosisId, runSource],
    queryFn: () => {
      const qs = new URLSearchParams({ run_source: runSource });
      if (diagnosisId) qs.set("diagnosis_id", diagnosisId);
      return apiRequest<RecoveryEligibility>(
        `/models/${modelId}/recovery/eligibility?${qs.toString()}`
      );
    },
    enabled: Boolean(modelId),
  });
}

export function useRetrainingJobs(modelId: string | null, runSource: string) {
  return useQuery({
    queryKey: ["retraining-jobs", modelId, runSource],
    queryFn: () => {
      const qs =
        runSource && runSource !== "all" ? `?run_source=${encodeURIComponent(runSource)}` : "";
      return apiRequest<RetrainingJobItem[]>(`/models/${modelId}/retraining/jobs${qs}`);
    },
    enabled: Boolean(modelId),
    refetchInterval: (query) => {
      const items = query.state.data ?? [];
      return items.some((j) => j.status === "queued" || j.status === "running") ? 1500 : false;
    },
  });
}

export function useStartRetrainingJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      modelId,
      payload,
    }: {
      modelId: string;
      payload: {
        source_diagnosis_id?: string | null;
        run_source: "benchmark_recovery" | "production_recovery";
        algorithm?: string;
        use_recent_verified_labels: boolean;
        require_recent_labels?: boolean;
        recency_weighting: boolean;
        class_weighting: boolean;
        hyperparam_tuning: boolean;
        probability_calibration: boolean;
        threshold_optimization: boolean;
        fairness_mitigation: boolean;
        eval_window_mode: "auto" | "locked_test_only";
        random_seed: number;
      };
    }) =>
      apiRequest<RetrainingJobItem>(`/models/${modelId}/retraining/jobs`, {
        method: "POST",
        body: JSON.stringify({ ...payload, run_async: true }),
      }),
    onSuccess: (_data, vars) => {
      qc.invalidateQueries({ queryKey: ["retraining-jobs", vars.modelId] });
      qc.invalidateQueries({ queryKey: ["recovery-eligibility", vars.modelId] });
    },
  });
}

export function useCancelRetrainingJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ jobId }: { modelId: string; jobId: string }) =>
      apiRequest<RetrainingJobItem>(`/retraining/jobs/${jobId}/cancel`, { method: "POST" }),
    onSuccess: (_data, vars) => {
      qc.invalidateQueries({ queryKey: ["retraining-jobs", vars.modelId] });
    },
  });
}

export function useApproveRetrainingJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ jobId, note }: { modelId: string; jobId: string; note: string }) =>
      apiRequest(`/retraining/jobs/${jobId}/approve`, {
        method: "POST",
        body: JSON.stringify({ note }),
      }),
    onSuccess: (_data, vars) => {
      qc.invalidateQueries({ queryKey: ["retraining-jobs", vars.modelId] });
      qc.invalidateQueries({ queryKey: ["models"] });
      qc.invalidateQueries({ queryKey: ["model-detail", vars.modelId] });
      qc.invalidateQueries({ queryKey: ["deployments"] });
      qc.invalidateQueries({ queryKey: ["diagnoses", vars.modelId] });
      qc.invalidateQueries({ queryKey: ["overview-summary"] });
      qc.invalidateQueries({ queryKey: ["recovery-eligibility", vars.modelId] });
    },
  });
}

export function useRejectRetrainingJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ jobId, note }: { modelId: string; jobId: string; note: string }) =>
      apiRequest<RetrainingJobItem>(`/retraining/jobs/${jobId}/reject`, {
        method: "POST",
        body: JSON.stringify({ note }),
      }),
    onSuccess: (_data, vars) => {
      qc.invalidateQueries({ queryKey: ["retraining-jobs", vars.modelId] });
      qc.invalidateQueries({ queryKey: ["model-detail", vars.modelId] });
    },
  });
}

export function useReports(modelId: string | null) {
  return useQuery({
    queryKey: ["reports", modelId],
    queryFn: () => {
      const qs = modelId ? `?model_id=${encodeURIComponent(modelId)}` : "";
      return apiRequest<ReportItem[]>(`/reports${qs}`);
    },
  });
}

export function useGenerateReport() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      modelId,
      payload,
    }: {
      modelId: string;
      payload: {
        model_version_id?: string | null;
        template_type:
          | "model_health"
          | "drift_analysis"
          | "fairness_reliability"
          | "executive_governance";
        detail_level: "executive" | "technical";
        report_format: "json" | "csv" | "html";
        source_type: "all" | "production" | "benchmark_replay" | "simulated_drift";
        window_label: "all" | "1h" | "24h" | "7d" | "30d";
      };
    }) =>
      apiRequest<ReportItem>(`/models/${modelId}/reports`, {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["reports"] });
      qc.invalidateQueries({ queryKey: ["overview-summary"] });
    },
  });
}

export function useDeploymentTimeline(modelId: string | null) {
  return useQuery({
    queryKey: ["deployment-timeline", modelId],
    queryFn: () => {
      const qs = modelId ? `?model_id=${encodeURIComponent(modelId)}` : "";
      return apiRequest<TimelineEventItem[]>(`/deployments/timeline${qs}`);
    },
  });
}

export function useAuditLogs(modelId: string | null) {
  return useQuery({
    queryKey: ["audit-logs", modelId],
    queryFn: () => {
      const qs = modelId ? `?model_id=${encodeURIComponent(modelId)}&limit=40` : "?limit=40";
      return apiRequest<
        Array<{
          id: string;
          actor: string;
          action: string;
          resource_type: string;
          resource_id: string;
          model_id: string | null;
          payload: Record<string, unknown>;
          created_at: string;
        }>
      >(`/audit-logs${qs}`);
    },
  });
}
