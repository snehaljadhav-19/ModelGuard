import { lazy, Suspense, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { LayoutShell } from "./components/LayoutShell";

const OverviewPage = lazy(() =>
  import("./pages/OverviewPage").then((m) => ({ default: m.OverviewPage }))
);
const ModelRegistryPage = lazy(() =>
  import("./pages/ModelRegistryPage").then((m) => ({ default: m.ModelRegistryPage }))
);
const LiveMonitoringPage = lazy(() =>
  import("./pages/LiveMonitoringPage").then((m) => ({ default: m.LiveMonitoringPage }))
);
const DriftDetectionPage = lazy(() =>
  import("./pages/DriftDetectionPage").then((m) => ({ default: m.DriftDetectionPage }))
);
const ReliabilityFairnessPage = lazy(() =>
  import("./pages/ReliabilityFairnessPage").then((m) => ({ default: m.ReliabilityFairnessPage }))
);
const AIDiagnosisPage = lazy(() =>
  import("./pages/AIDiagnosisPage").then((m) => ({ default: m.AIDiagnosisPage }))
);
const RecoveryRetrainingPage = lazy(() =>
  import("./pages/RecoveryRetrainingPage").then((m) => ({ default: m.RecoveryRetrainingPage }))
);
const ReportsHistoryPage = lazy(() =>
  import("./pages/ReportsHistoryPage").then((m) => ({ default: m.ReportsHistoryPage }))
);

function RouteFallback() {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
      Loading module…
    </div>
  );
}

export default function App() {
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);

  return (
    <BrowserRouter>
      <LayoutShell selectedModelId={selectedModelId} onSelectModel={setSelectedModelId}>
        <Suspense fallback={<RouteFallback />}>
          <Routes>
            <Route path="/" element={<OverviewPage selectedModelId={selectedModelId} onSelectModel={setSelectedModelId} />} />
            <Route
              path="/registry"
              element={
                <ModelRegistryPage
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                />
              }
            />
            <Route
              path="/monitoring"
              element={
                <LiveMonitoringPage
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                />
              }
            />
            <Route
              path="/drift"
              element={
                <DriftDetectionPage
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                />
              }
            />
            <Route
              path="/reliability"
              element={
                <ReliabilityFairnessPage
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                />
              }
            />
            <Route
              path="/diagnosis"
              element={
                <AIDiagnosisPage
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                />
              }
            />
            <Route
              path="/retraining"
              element={
                <RecoveryRetrainingPage
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                />
              }
            />
            <Route
              path="/reports"
              element={
                <ReportsHistoryPage
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                />
              }
            />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </LayoutShell>
    </BrowserRouter>
  );
}
