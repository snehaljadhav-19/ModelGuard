import test from "node:test";
import assert from "node:assert/strict";
import { selectedWorkflowModel, workflowSteps, comparableDriftRuns } from "../src/lib/workflow.ts";

test("guided workflow tracks selected model, not fleet or older reports", () => {
  const a = {id:"a", missing_prerequisites:[], current_report:true};
  const b = {id:"b", missing_prerequisites:["labels","fairness"], current_report:false};
  assert.equal(selectedWorkflowModel([a,b], "b"), b);
  assert.deepEqual(workflowSteps(b).map(x => x.done), [true,true,true,false,true,false]);
  assert.ok(workflowSteps(a).every(x => x.done));
  assert.ok(workflowSteps(undefined).every(x => !x.done));
});
test("trend separates versions, sources, windows, thresholds and insufficient observations", () => {
  const base = {model_version_id:"v1", source_type:"benchmark_replay", window_label:"all",
    overall_status:"drift_detected", thresholds:{psi:0.2}, created_at:"2026-01-01T00:00:00Z",share_drifted_features:0.2};
  const comparable = {...base, created_at:"2026-01-02T00:00:00Z",share_drifted_features:0.4};
  const runs = [comparable, {...base,source_type:"simulated_drift"}, {...base,window_label:"1h"},
    {...base,model_version_id:"v2"}, {...base,thresholds:{psi:0.4}},
    {...base,overall_status:"insufficient_evidence"}, base];
  assert.deepEqual(comparableDriftRuns(runs, base).map(x => x.drifted_pct),[20,40]);
});
