import type { DriftRunSummary, FleetModelCard } from "../api/client";

export function selectedWorkflowModel(models: FleetModelCard[], selectedId: string | null) {
  return models.find((m) => m.id === selectedId) ?? models[0];
}

export function workflowSteps(selected: FleetModelCard | undefined) {
  const missing = selected?.missing_prerequisites ?? [];
  return [
    { label: "1. Seed Benchmarks", route: "/registry", done: Boolean(selected) },
    { label: "2. Generate Predictions", route: "/monitoring", done: Boolean(selected && !missing.includes("monitoring")) },
    { label: "3. Run Drift Check", route: "/drift", done: Boolean(selected && !missing.includes("drift")) },
    { label: "4. Reliability & Labels", route: "/reliability", done: Boolean(selected && !["reliability", "labels", "fairness"].some((key) => missing.includes(key))) },
    { label: "5. Run AI Diagnosis", route: "/diagnosis", done: Boolean(selected && !missing.includes("diagnosis")) },
    { label: "6. Export Report", route: "/reports", done: Boolean(selected?.current_report) },
  ];
}

export function comparableDriftRuns(runs: DriftRunSummary[], selected: DriftRunSummary | undefined | null) {
  const thresholdKey = (r: DriftRunSummary) => JSON.stringify(Object.entries(r.thresholds ?? {}).sort());
  return runs.filter((r) => selected && r.model_version_id === selected.model_version_id
    && r.source_type === selected.source_type && r.window_label === selected.window_label
    && thresholdKey(r) === thresholdKey(selected)
    && ["no_significant_drift", "drift_detected"].includes(r.overall_status))
    .sort((a, b) => a.created_at.localeCompare(b.created_at))
    .map((r) => ({
      label: new Date(r.created_at).toLocaleString(),
      source: r.source_type,
      drifted_pct: Math.round(r.share_drifted_features * 1000) / 10,
    }));
}
