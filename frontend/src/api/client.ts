import { z } from "zod";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";

const TOKEN_STORAGE_KEY = "modelguard_admin_token";

export function getStoredAdminToken(): string {
  try {
    return sessionStorage.getItem(TOKEN_STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

export function setStoredAdminToken(token: string): void {
  try {
    if (token.trim()) {
      sessionStorage.setItem(TOKEN_STORAGE_KEY, token.trim());
    } else {
      sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  } catch {
    // ignore storage errors
  }
}

/** Authenticated SSE via fetch, with replay cursor and cleanup. */
export function subscribeToEvents(
  path: string,
  onEvent: (event: string, data: string) => void,
  onState?: (state: "connected" | "reconnecting") => void,
): () => void {
  const controller = new AbortController();
  let cursor = "";
  let timer: ReturnType<typeof setTimeout> | undefined;
  async function connect() {
    if (controller.signal.aborted) return;
    try {
      const headers = new Headers({ Accept: "text/event-stream" });
      const token = getStoredAdminToken();
      if (token) headers.set("X-ModelGuard-Token", token);
      if (cursor) headers.set("Last-Event-ID", cursor);
      const response = await fetch(API_BASE + path, { headers, signal: controller.signal });
      if (!response.ok || !response.body) {
        onState?.("reconnecting");
        // A rejected token needs user action, not endless authentication retries.
        if ([401, 403, 503].includes(response.status)) return;
        throw new Error("SSE unavailable");
      }
      onState?.("connected");
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      try {
        while (!controller.signal.aborted) {
          const chunk = await reader.read();
          if (chunk.done) break;
          buffer += decoder.decode(chunk.value, { stream: true });
          let separator: RegExpMatchArray | null;
          while ((separator = buffer.match(/\r?\n\r?\n/)) && separator.index !== undefined) {
            const frame = buffer.slice(0, separator.index);
            buffer = buffer.slice(separator.index + separator[0].length);
            let event = "message";
            const lines: string[] = [];
            for (const line of frame.split(/\r?\n/)) {
              if (line.startsWith("id:")) cursor = line.slice(3).trim();
              if (line.startsWith("event:")) event = line.slice(6).trim();
              if (line.startsWith("data:")) lines.push(line.slice(5).replace(/^ /, ""));
            }
            if (lines.length) onEvent(event, lines.join("\n"));
          }
        }
      } finally {
        reader.releaseLock();
      }
    } catch {
      // Network interruption: reconnect with the most recent event cursor.
    }
    if (!controller.signal.aborted) {
      onState?.("reconnecting");
      timer = setTimeout(() => void connect(), 1500);
    }
  }
  void connect();
  return () => {
    controller.abort();
    if (timer !== undefined) clearTimeout(timer);
  };
}

export class ApiError extends Error {
  code: string;
  status: number;
  details: Record<string, unknown>;

  constructor(code: string, message: string, status: number, details: Record<string, unknown> = {}) {
    super(message);
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
  schema?: z.ZodType<T>
): Promise<T> {
  const token = getStoredAdminToken();
  const headers = new Headers(options.headers);
  if (token) {
    headers.set("X-ModelGuard-Token", token);
  }
  if (options.body && !(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  });

  const contentType = res.headers.get("content-type") ?? "";
  const isJson = contentType.includes("application/json");
  const data = isJson ? await res.json() : await res.text();

  if (!res.ok) {
    if (isJson && data && typeof data === "object" && "error" in data) {
      const err = (data as { error: { code?: string; message?: string; details?: Record<string, unknown> } }).error;
      throw new ApiError(
        err.code ?? "API_ERROR",
        err.message ?? `Request failed (${res.status})`,
        res.status,
        err.details ?? {}
      );
    }
    throw new ApiError("HTTP_ERROR", `Backend responded with HTTP ${res.status}`, res.status);
  }

  if (schema) {
    return schema.parse(data);
  }
  return data as T;
}

export const SystemStatusSchema = z.object({
  environment: z.string(),
  localhost_dev_mode: z.boolean(),
  auth_required: z.boolean(),
  gemini_configured: z.boolean(),
  ai_diagnosis_mode: z.string(),
  supported_tasks: z.array(z.string()),
  python_version: z.string(),
  architecture: z.string(),
  min_drift_sample_size: z.number(),
  min_fairness_group_size: z.number(),
  package_versions: z.record(z.string(), z.string()),
});

export type SystemStatus = z.infer<typeof SystemStatusSchema>;

export const DatasetSchema = z.object({
  id: z.string(),
  name: z.string(),
  slug: z.string(),
  source_type: z.string(),
  source_reference: z.string(),
  license: z.string(),
  task_type: z.string(),
  target_column: z.string(),
  positive_label: z.string().nullable(),
  entity_column: z.string().nullable(),
  timestamp_column: z.string().nullable(),
  sensitive_columns: z.array(z.string()),
  feature_schema: z.record(z.string(), z.unknown()),
  quality_profile: z.record(z.string(), z.unknown()),
  split_strategy: z.string(),
  split_summary: z.record(z.string(), z.unknown()),
  raw_sha256: z.string(),
  schema_hash: z.string(),
  row_count_raw: z.number(),
  row_count_dedup: z.number(),
  duplicates_removed: z.number(),
  random_seed: z.number(),
  created_at: z.string(),
});

export type DatasetItem = z.infer<typeof DatasetSchema>;

export const ModelVersionSchema = z.object({
  id: z.string(),
  model_id: z.string(),
  version_number: z.number(),
  mlflow_model_name: z.string(),
  mlflow_version: z.string(),
  mlflow_run_id: z.string(),
  lifecycle_status: z.string(),
  is_active_champion: z.boolean(),
  algorithm: z.string(),
  hyperparams: z.record(z.string(), z.unknown()),
  serialization_format: z.string(),
  skops_trusted_types: z.array(z.string()),
  artifact_sha256: z.string(),
  schema_hash: z.string(),
  decision_threshold: z.number().nullable(),
  split_strategy: z.string(),
  split_summary: z.record(z.string(), z.unknown()),
  val_metrics: z.record(z.string(), z.unknown()),
  locked_test_metrics: z.record(z.string(), z.unknown()),
  training_duration_ms: z.number(),
  random_seed: z.number(),
  notes: z.string(),
  created_at: z.string(),
});

export type ModelVersionItem = z.infer<typeof ModelVersionSchema>;

export const ModelSummarySchema = z.object({
  id: z.string(),
  name: z.string(),
  mlflow_model_name: z.string(),
  dataset_id: z.string(),
  dataset_name: z.string(),
  description: z.string(),
  task_type: z.string(),
  target_column: z.string(),
  positive_label: z.string().nullable(),
  sensitive_columns: z.array(z.string()),
  active_version_id: z.string().nullable(),
  version_count: z.number(),
  active_version: ModelVersionSchema.nullable(),
  created_at: z.string(),
  updated_at: z.string(),
});

export type ModelSummaryItem = z.infer<typeof ModelSummarySchema>;

export const ModelDetailSchema = ModelSummarySchema.extend({
  feature_schema: z.record(z.string(), z.unknown()),
  versions: z.array(ModelVersionSchema),
  mlflow_champion_alias_version: z.string().nullable(),
});

export type ModelDetailItem = z.infer<typeof ModelDetailSchema>;

export const DeploymentEventSchema = z.object({
  id: z.string(),
  model_id: z.string(),
  from_version_id: z.string().nullable(),
  to_version_id: z.string(),
  to_mlflow_version: z.string(),
  to_artifact_sha256: z.string(),
  event_type: z.string(),
  actor: z.string(),
  reason: z.string(),
  metrics_snapshot: z.record(z.string(), z.unknown()),
  created_at: z.string(),
});

export type DeploymentEventItem = z.infer<typeof DeploymentEventSchema>;

export interface AlgorithmOption {
  key: string;
  label: string;
  task_family: string;
  default_params: Record<string, unknown>;
  serialization_format: string;
}

export interface BenchmarkSpec {
  key: "credit_default" | "adult_income" | "california_housing";
  name: string;
  task_type: string;
  source_reference: string;
  license: string;
  sensitive_columns: string[];
  default_algorithm: string;
}

export interface FleetModelCard {
  id: string;
  name: string;
  dataset_name: string;
  task_type: string;
  active_version_number: number | null;
  mlflow_version: string | null;
  algorithm: string | null;
  locked_test_metrics: Record<string, unknown>;
  fleet_status:
    | "healthy"
    | "monitor"
    | "insufficient_evidence"
    | "pending_labels"
    | "investigation_required"
    | "action_required"
    | "approval_pending";
  evidence_coverage: string;
  missing_prerequisites?: string[];
  next_action?: { label: string; route: string };
  total_predictions: number;
  latest_drift_status: string;
  latest_recovery_decision: string;
  latest_recovery_approval: string;
  pending_candidates: number;
  recovery_deployment_state: string;
  drift_alert_sources: string[];
  current_report: boolean;
}

export interface TimelineEventItem {
  id: string;
  kind: string;
  model_id: string;
  model_name: string;
  summary: string;
  reason: string;
  actor: string;
  created_at: string;
  sha256: string | null;
}

export interface OverviewSummary {
  datasets_count: number;
  models_count: number;
  classification_models_count: number;
  regression_models_count: number;
  active_champions_count: number;
  requiring_investigation_count: number;
  awaiting_labels_count: number;
  insufficient_evidence_count?: number;
  recent_drift_alerts_count: number;
  pending_candidates_count: number;
  rejected_candidates_count: number;
  versions_count: number;
  deployment_events_count: number;
  reports_count: number;
  models: FleetModelCard[];
  recent_activity: TimelineEventItem[];
  methodology_note: string;
}

export interface ReportItem {
  id: string;
  model_id: string;
  model_version_id: string;
  version_number: number;
  template_type: string;
  detail_level: string;
  report_format: "json" | "csv" | "html";
  source_type: string;
  window_label: string;
  title: string;
  artifact_sha256: string;
  file_size_bytes: number;
  lineage: Record<string, unknown>;
  evidence_coverage: {
    covered_count?: number;
    total_count?: number;
    unavailable_modules?: string[];
    modules?: Record<string, boolean>;
  };
  generated_by: string;
  created_at: string;
}

export interface ArtifactVerifyResult {
  valid: boolean;
  reason: string;
  computed_sha256: string | null;
  expected_sha256: string;
  serialization_format?: string | null;
  skops_file?: string | null;
}

export interface MonitoringSummary {
  model_id: string;
  task_type: string;
  total_predictions: number;
  succeeded_count: number;
  prediction_failure_count: number;
  prediction_failure_rate_pct: number;
  missing_value_rows: number;
  unseen_category_rows: number;
  inference_latency_ms: {
    p50: number;
    p95: number;
    p99: number;
    avg: number;
  };
  batch_processing_ms: {
    avg: number;
    latest: number;
  };
  throughput_per_min: number;
  source_breakdown: {
    production: number;
    benchmark_replay: number;
    simulated_drift: number;
  };
  live_performance: {
    status: "pending_labels" | "evaluated";
    evaluated_count: number;
    eligible_count: number;
    label_coverage_pct: number;
    metrics: Record<string, number | null> | null;
    model_error_count: number | null;
    model_error_rate_pct: number | null;
  };
  prediction_distribution: Array<{ bin: string; count: number }>;
  batches_count: number;
}

export interface PredictionLogItem {
  id: string;
  request_id: string;
  batch_id: string;
  model_id: string;
  model_version_id: string;
  version_number: number;
  mlflow_version: string;
  source_type: string;
  status: string;
  error_message: string | null;
  external_row_id: string | null;
  predicted_label: string | null;
  predicted_proba: number | null;
  predicted_value: number | null;
  inference_latency_ms: number;
  missing_fields: string[];
  unseen_categories: Record<string, string>;
  schema_warnings: string[];
  true_label: string | null;
  label_revision_count: number;
  created_at: string;
}

export interface LabelRevisionItem {
  id: string;
  prediction_id: string;
  previous_label: string | null;
  new_label: string;
  action: string;
  reason: string;
  actor: string;
  created_at: string;
}

export interface ReplayResponse {
  batch_id: string;
  source_type: string;
  sample_size: number;
  succeeded_count: number;
  failed_count: number;
  applied_transforms: Array<Record<string, unknown>>;
  labels_attached: number;
  labels_blocked_reason: string | null;
}

export interface LabelAttachResponse {
  attached_count: number;
  corrected_count: number;
  rejected_duplicates: number;
  rejected_synthetic: number;
  rejected_invalid: number;
  errors: Array<{ prediction_id: string; reason: string }>;
}

export interface FeatureDriftItem {
  id: string;
  feature_name: string;
  feature_type: string;
  status: "no_significant_drift" | "drift_detected" | "insufficient_evidence" | "not_applicable";
  severity: string;
  test_name: string;
  test_statistic: number | null;
  p_value: number | null;
  fdr_q_value: number | null;
  psi: number | null;
  wasserstein_norm: number | null;
  js_distance: number | null;
  missing_rate_ref: number;
  missing_rate_cur: number;
  missing_rate_delta: number;
  unseen_category_rate: number;
  practical_trigger: boolean;
  statistical_trigger: boolean;
  explanation: string;
  distribution: {
    bins?: Array<{ bin: string; reference_pct: number; current_pct: number }>;
  };
}

export interface DriftRunSummary {
  id: string;
  model_id: string;
  model_version_id: string;
  version_number: number;
  source_type: string;
  window_label: string;
  overall_status:
    | "no_significant_drift"
    | "drift_detected"
    | "insufficient_evidence"
    | "not_applicable";
  raw_sample_size: number;
  unique_sample_size: number;
  reference_sample_size: number;
  dedup_removed_count: number;
  low_sample_warning: boolean;
  features_evaluated: number;
  features_drifted: number;
  features_insufficient: number;
  features_not_applicable: number;
  share_drifted_features: number;
  prediction_drift: Record<string, unknown>;
  performance_delta: Record<string, unknown>;
  concept_drift_assessment: Record<string, unknown>;
  thresholds: Record<string, number>;
  evidently_summary: Record<string, unknown>;
  reconciliation_note: string;
  has_evidently_report: boolean;
  actor: string;
  created_at: string;
}

export interface DriftRunDetail extends DriftRunSummary {
  features: FeatureDriftItem[];
}

export interface FairnessGroupItem {
  id: string;
  sensitive_attribute: string;
  group_value: string;
  group_size: number;
  low_sample_warning: boolean;
  metrics: Record<string, number | null>;
  confidence_intervals: Record<string, Array<number | null>>;
}

export interface ReliabilityRunItem {
  id: string;
  model_id: string;
  model_version_id: string;
  version_number: number;
  source_type: string;
  window_label: string;
  task_type: string;
  status: string;
  eligible_count: number;
  evaluated_count: number;
  label_coverage_pct: number;
  metrics: Record<string, number | null>;
  baseline_metrics: Record<string, number | null>;
  confidence_intervals: Record<string, Array<number | null>>;
  diagnostics: Record<string, unknown>;
  fairness_status: string;
  fairness_summary: Record<string, unknown>;
  fairness_groups: FairnessGroupItem[];
  actor: string;
  created_at: string;
}

export interface ThresholdEvalResult {
  status: string;
  note?: string;
  threshold: number;
  evaluated_count: number;
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1?: number;
  positive_rate_pred?: number;
  confusion_matrix?: { tn: number; fp: number; fn: number; tp: number };
}

export interface ShapRunItem {
  id: string;
  model_id: string;
  model_version_id: string;
  version_number: number;
  source_type: string;
  explainer_type: string;
  output_scale: string;
  background_sample_size: number;
  evaluated_sample_size: number;
  additivity_max_error: number | null;
  additivity_passed: boolean;
  spearman_rank_corr: number | null;
  global_importance: Array<{
    feature: string;
    baseline_mean_abs_shap: number;
    current_mean_abs_shap: number;
    delta: number;
  }>;
  notes: string;
  actor: string;
  created_at: string;
}

export interface LocalShapResult {
  prediction_id: string;
  request_id: string;
  version_number: number;
  explainer_type: string;
  output_scale: string;
  base_value: number;
  model_output: number;
  reconstructed_output: number;
  additivity_error: number;
  additivity_passed: boolean;
  predicted_label: string | null;
  predicted_proba: number | null;
  predicted_value: number | null;
  contributions: Array<{
    feature: string;
    feature_value: unknown;
    shap_value: number;
  }>;
  disclaimer: string;
}

export interface DiagnosisFindingItem {
  kind: string;
  title: string;
  status: string;
  severity: string;
  evidence_strength: string;
  summary: string;
  contributing_factors: string[];
  evidence_ids: string[];
  target_route: string;
}

export interface RecommendationItem {
  id: string;
  diagnosis_id: string;
  model_id: string;
  priority: number;
  category: string;
  action_title: string;
  purpose: string;
  evidence_strength: string;
  evidence_ids: string[];
  target_route: string;
  status: "new" | "needs_investigation" | "ready_for_action" | "deferred" | "resolved";
  resolution_type?: "" | "manual_acknowledged" | "verified_resolution";
  verification_evidence?: Record<string, unknown>;
  verification_note: string;
  updated_by: string;
  updated_at: string;
  created_at: string;
}

export interface RecoveryHandoffPayload {
  model_id: string;
  model_version_id: string;
  version_number: number;
  mlflow_version: string;
  retraining_recommended: boolean;
  proposed_action: string;
  evidence_ids: string[];
  required_validation_checks: string[];
}

export interface DiagnosisItem {
  id: string;
  model_id: string;
  model_version_id: string;
  version_number: number;
  source_type: string;
  window_label: string;
  drift_run_id: string | null;
  reliability_run_id: string | null;
  shap_run_id: string | null;
  source_mode: "deterministic_only" | "gemini_assisted" | "gemini_fallback";
  llm_model: string | null;
  fallback_reason: string | null;
  overall_status:
    | "healthy"
    | "monitor"
    | "investigation_required"
    | "action_required"
    | "insufficient_evidence";
  summary: string;
  findings: DiagnosisFindingItem[];
  contradictions: string[];
  stale_warnings: string[];
  evidence_packet: Record<string, unknown>;
  recovery_handoff: RecoveryHandoffPayload;
  recommendations: RecommendationItem[];
  actor: string;
  created_at: string;
}

export interface DiagnosisQAResult {
  diagnosis_id: string;
  source_mode: "deterministic_only" | "gemini_assisted" | "gemini_fallback";
  fallback_reason: string | null;
  read_only_notice: string;
  facts: string[];
  hypotheses: string[];
  insufficient_information: string[];
  cited_evidence_ids: string[];
}

export interface RecoveryEligibility {
  model_id: string;
  champion_version_id?: string;
  champion_version_number?: number;
  champion_algorithm?: string;
  task_type?: string;
  run_source: string;
  outcome:
    | "continue_monitoring"
    | "collect_labels"
    | "investigate_data_quality"
    | "review_fairness"
    | "retraining_recommended"
    | "retraining_blocked";
  recovery_mode?: "evidence_supported" | "experimental_benchmark" | "blocked";
  evidence_sufficient_for_recovery?: boolean;
  retraining_rationale?: string;
  retraining_allowed: boolean;
  blocked_reason: string | null;
  verified_recent_labels_count: number;
  synthetic_rows_excluded_count: number;
  locked_test_eval_count: number;
  fresh_holdout_available: boolean;
  source_diagnosis_id: string | null;
  source_diagnosis_status?: string | null;
  actions: Array<{ key: string; title: string; status: string; detail: string }>;
  techniques: Array<{ key: string; label: string; supported: boolean; reason: string }>;
  compatible_algorithms?: Array<{ key: string; label: string }>;
}

export interface RetrainingGateCheck {
  key: string;
  label: string;
  passed: boolean;
  detail: string;
}

export interface RetrainingSideSummary {
  version_id: string;
  version_number: number;
  algorithm: string;
  threshold: number | null;
  metrics: Record<string, number | null>;
  confidence_intervals: Record<string, [number, number] | null>;
  latency_ms: { p50: number; p95: number };
  fairness: {
    status: string;
    max_dp_diff: number | null;
    max_eodds_diff: number | null;
  };
}

export interface RetrainingJobItem {
  id: string;
  model_id: string;
  source_diagnosis_id: string | null;
  champion_version_id: string;
  candidate_version_id: string | null;
  run_source: "benchmark_recovery" | "production_recovery";
  status: "queued" | "running" | "completed" | "failed" | "cancelled" | "blocked";
  eligibility_outcome: string;
  blocked_reason: string | null;
  error_message: string | null;
  cancel_requested: boolean;
  current_stage: string;
  progress_pct: number;
  stage_log: Array<{ stage: string; progress_pct: number; message: string; at: string }>;
  config: Record<string, unknown>;
  verified_labels_used_count: number;
  evaluation_split_name: string;
  holdout_eval_count: number;
  comparison: {
    scope_integrity_version?: number;
    evaluation_split_name?: string;
    sample_count?: number;
    primary_metric?: string;
    primary_delta?: number;
    champion?: RetrainingSideSummary;
    candidate?: RetrainingSideSummary;
    calibration?: {
      champion_brier: number | null;
      candidate_brier: number | null;
      champion_ece: number;
      candidate_ece: number;
    } | null;
    holdout_reuse_warning?: boolean;
  };
  gate_decision: "pending" | "candidate_eligible" | "retain_champion" | "blocked" | "failed";
  gate_checks: RetrainingGateCheck[];
  approval_status: "not_applicable" | "pending" | "approved" | "rejected";
  approval_note: string;
  approved_by: string | null;
  approved_at: string | null;
  created_by: string;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
  updated_at: string;
}
