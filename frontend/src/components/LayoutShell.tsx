import { useState, type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Boxes,
  FileText,
  KeyRound,
  LayoutDashboard,
  Menu,
  RefreshCw,
  Scale,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  X,
} from "lucide-react";
import { getStoredAdminToken, setStoredAdminToken } from "../api/client";
import { useModels, useSystemStatus } from "../api/hooks";

interface NavItem {
  num: string;
  label: string;
  to: string;
  icon: typeof LayoutDashboard;
  phase?: string;
}

export const NAV_ITEMS: NavItem[] = [
  { num: "01", label: "Overview Dashboard", to: "/", icon: LayoutDashboard },
  { num: "02", label: "Model Registry", to: "/registry", icon: Boxes },
  { num: "03", label: "Live Monitoring", to: "/monitoring", icon: Activity },
  { num: "04", label: "Drift Detection", to: "/drift", icon: TrendingUp },
  {
    num: "05",
    label: "Reliability & Fairness",
    to: "/reliability",
    icon: Scale,
  },
  {
    num: "06",
    label: "AI Diagnosis",
    to: "/diagnosis",
    icon: Sparkles,
  },
  {
    num: "07",
    label: "Recovery & Retraining",
    to: "/retraining",
    icon: RefreshCw,
  },
  {
    num: "08",
    label: "Reports & History",
    to: "/reports",
    icon: FileText,
  },
];

interface LayoutShellProps {
  selectedModelId: string | null;
  onSelectModel: (id: string | null) => void;
  children: ReactNode;
}

export function LayoutShell({ selectedModelId, onSelectModel, children }: LayoutShellProps) {
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [tokenOpen, setTokenOpen] = useState(false);
  const [tokenInput, setTokenInput] = useState(getStoredAdminToken());

  const { data: status, isError: statusError } = useSystemStatus();
  const { data: models } = useModels();

  const handleSaveToken = () => {
    setStoredAdminToken(tokenInput);
    window.location.reload();
  };

  const sidebarContent = (
    <div className="flex h-full flex-col bg-navy-950 text-slate-200">
      <div className="flex items-center justify-between border-b border-white/10 px-5 py-5">
        <div className="flex items-center gap-3">
          <span className="inline-flex h-9 w-9 items-center justify-center rounded-xl bg-brand-600/25 text-brand-400 ring-1 ring-brand-400/40">
            <ShieldCheck className="h-5 w-5" />
          </span>
          <div>
            <p className="text-base font-semibold leading-tight tracking-tight text-white">
              ModelGuard
            </p>
            <p className="text-[11px] font-medium text-slate-400">MLOps Reliability Suite</p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => setDrawerOpen(false)}
          className="rounded-lg p-1.5 text-slate-400 hover:bg-white/10 hover:text-white lg:hidden"
          aria-label="Close navigation"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4" aria-label="Primary modules">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              onClick={() => setDrawerOpen(false)}
              className={({ isActive }) =>
                [
                  "group flex items-center justify-between rounded-xl px-3 py-2.5 text-sm font-medium transition-colors",
                  isActive
                    ? "bg-brand-600 text-white shadow-sm shadow-brand-700/30"
                    : "text-slate-300 hover:bg-navy-800 hover:text-white",
                ].join(" ")
              }
            >
              {({ isActive }) => (
                <>
                  <span className="flex items-center gap-2.5 truncate">
                    <span
                      className={`font-mono text-[11px] ${
                        isActive ? "text-brand-100" : "text-slate-500 group-hover:text-brand-400"
                      }`}
                    >
                      {item.num}
                    </span>
                    <Icon className="h-4 w-4 shrink-0" />
                    <span className="truncate">{item.label}</span>
                  </span>
                  {item.phase ? (
                    <span
                      className={`ml-2 shrink-0 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                        isActive
                          ? "bg-white/20 text-white"
                          : "bg-navy-800 text-slate-400 ring-1 ring-white/10"
                      }`}
                    >
                      {item.phase.replace("Phase ", "P")}
                    </span>
                  ) : null}
                </>
              )}
            </NavLink>
          );
        })}
      </nav>

      <div className="border-t border-white/10 p-4">
        <div className="rounded-xl bg-navy-900 p-3 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-medium text-slate-300">Release</span>
            <span className="inline-flex items-center gap-1 font-mono text-[11px] text-emerald-400">
              <BarChart3 className="h-3 w-3" />
              v1.1.2
            </span>
          </div>
          <p className="mt-1.5 leading-relaxed text-slate-400">
            All 8 connected modules live. Real ML metrics only — zero simulated KPIs.
          </p>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-slate-50 text-navy-950">
      {/* Desktop sidebar */}
      <aside className="hidden w-72 shrink-0 lg:block lg:sticky lg:top-0 lg:h-screen">
        {sidebarContent}
      </aside>

      {/* Mobile drawer */}
      {drawerOpen ? (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-navy-950/60 backdrop-blur-sm"
            onClick={() => setDrawerOpen(false)}
          />
          <aside className="relative z-10 h-full w-72 shadow-2xl">{sidebarContent}</aside>
        </div>
      ) : null}

      {/* Main area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white/95 px-4 py-3 backdrop-blur sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setDrawerOpen(true)}
              className="rounded-lg border border-slate-200 p-2 text-navy-900 hover:bg-slate-100 lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>

            <div className="flex items-center gap-2">
              <label htmlFor="active-model-select" className="hidden text-xs font-medium text-slate-500 sm:inline">
                Active Model
              </label>
              <select
                id="active-model-select"
                value={selectedModelId ?? ""}
                onChange={(e) => onSelectModel(e.target.value || null)}
                className="max-w-[220px] rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-navy-900 focus:border-brand-600 focus:outline-none focus:ring-2 focus:ring-brand-100 sm:max-w-xs"
              >
                <option value="">All Registered Models</option>
                {(models ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} ({m.task_type === "regression" ? "REG" : "CLF"})
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {status ? (
              <>
                <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-1 text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                  {status.python_version === "restricted"
                    ? "API Online"
                    : `API Online · Py ${status.python_version}`}
                </span>
                <span className="hidden items-center gap-1 rounded-full bg-brand-50 px-2.5 py-1 text-[11px] font-semibold text-brand-700 ring-1 ring-brand-100 sm:inline-flex">
                  {status.gemini_configured ? "Gemini Assisted" : "Deterministic Mode"}
                </span>
              </>
            ) : statusError ? (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-red-50 px-2.5 py-1 text-[11px] font-semibold text-red-700 ring-1 ring-red-200">
                <span className="h-1.5 w-1.5 rounded-full bg-red-500" />
                API Offline
              </span>
            ) : (
              <span className="rounded-full bg-slate-100 px-2.5 py-1 text-[11px] font-medium text-slate-500">
                Connecting...
              </span>
            )}

            <button
              type="button"
              onClick={() => setTokenOpen((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-navy-900 hover:bg-slate-50"
              title="Configure optional X-ModelGuard-Token header"
            >
              <KeyRound className="h-3.5 w-3.5 text-brand-600" />
              <span className="hidden sm:inline">
                {getStoredAdminToken() ? "Token Set" : status?.auth_required ? "Auth Req." : "Dev Auth"}
              </span>
            </button>
          </div>
        </header>

        {tokenOpen ? (
          <div className="border-b border-brand-100 bg-brand-50/70 px-4 py-3 sm:px-6">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="font-semibold text-navy-900">Admin Token (Session Only):</span>
              <input
                type="password"
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
                placeholder="MODELGUARD_ADMIN_TOKEN (optional in localhost dev)"
                className="w-64 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs focus:border-brand-600 focus:outline-none"
              />
              <button
                type="button"
                onClick={handleSaveToken}
                className="rounded-lg bg-brand-600 px-3 py-1.5 font-semibold text-white hover:bg-brand-700"
              >
                Save
              </button>
              <button
                type="button"
                onClick={() => {
                  setTokenInput("");
                  setStoredAdminToken("");
                  window.location.reload();
                }}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-medium text-slate-700 hover:bg-slate-50"
              >
                Clear
              </button>
            </div>
          </div>
        ) : null}

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
          {children}
        </main>
      </div>
    </div>
  );
}
