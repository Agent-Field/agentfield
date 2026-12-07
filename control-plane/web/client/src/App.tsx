import { lazy, Suspense, type ComponentType, type ReactNode } from "react";
import { Navigate, Route, BrowserRouter as Router, Routes, useParams } from 'react-router';
import { QueryClientProvider } from "@tanstack/react-query";
import { RootRedirect } from "./components/RootRedirect";
import { NodeRedirect } from "./components/NodeRedirect";
import { ModeProvider } from "./contexts/ModeContext";
import { ThemeProvider } from "./components/theme-provider";
import { AppLayout } from "./components/AppLayout";
import { NewDashboardPage } from "./pages/NewDashboardPage";
import { NewSettingsPage } from "./pages/NewSettingsPage";
import { AgentsPage } from "./pages/AgentsPage";
import { AgentsMapPage } from "./pages/AgentsMapPage";
import { RunsLogPage } from "./pages/runLog/RunsLogPage";
import { RoutesPage } from "./pages/routes/RoutesPage";
import { RouteCreate } from "./pages/routes/RouteCreate";
import { RouteDetail } from "./pages/routes/RouteDetail";
import { RunDetailPage } from "./pages/RunDetailPage";
import { VerifyProvenancePage } from "./pages/VerifyProvenancePage";
import { ComparisonPage } from "./pages/ComparisonPage";
import { PlaygroundPage } from "./pages/PlaygroundPage";
import { AccessManagementPage } from "./pages/AccessManagementPage";
import { TriggersPage } from "./pages/TriggersPage";
import { IntegrationsPage } from "./pages/IntegrationsPage";
import { DiscoveryPage } from "./pages/DiscoveryPage";
import { AuthProvider } from "./contexts/AuthContext";
import { AuthGuard } from "./components/AuthGuard";
import { queryClient } from "./lib/query-client";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { NotificationProvider } from "./components/ui/notification";
import { Skeleton } from "./components/ui/skeleton";

// The Logs explorer is split out so the main bundle does not carry it; it loads
// the first time someone opens it.
// A deploy replaces the hashed page chunks, so a tab opened before it asks for
// files that no longer exist and the page never loads. Reload once to pick up
// the new build; the session flag stops a reload loop when the chunk is really
// gone for some other reason, and is cleared once a chunk loads again.
const RELOADED_FOR_CHUNK = "af_reloaded_for_chunk";
function lazyReload<T extends ComponentType<object>>(factory: () => Promise<{ default: T }>) {
  return lazy(() =>
    factory().then(
      (mod) => {
        try { sessionStorage.removeItem(RELOADED_FOR_CHUNK); } catch { /* storage may be blocked */ }
        return mod;
      },
      (err) => {
        let already = false;
        try { already = sessionStorage.getItem(RELOADED_FOR_CHUNK) === "1"; sessionStorage.setItem(RELOADED_FOR_CHUNK, "1"); } catch { /* storage may be blocked */ }
        if (!already) {
          window.location.reload();
          return new Promise<{ default: T }>(() => {});
        }
        throw err;
      },
    ),
  );
}

const LogsPage = lazyReload(() => import("./pages/fleetLogs/LogsPage"));

/** Each lazy page carries its own Suspense fallback so a slow chunk never blanks the shell. */
function lazyPage(page: ReactNode) {
  return (
    <Suspense
      fallback={
        <div className="flex flex-col gap-4" aria-busy="true">
          <Skeleton className="h-8 w-64" />
          <Skeleton className="h-64 w-full rounded-xl" />
        </div>
      }
    >
      {page}
    </Suspense>
  );
}

function getRouterBasename(): string {
  const configuredBase = import.meta.env.VITE_BASE_PATH;
  if (configuredBase && configuredBase !== "/") {
    return configuredBase;
  }

  if (typeof window !== "undefined" && window.location.pathname.startsWith("/ui")) {
    return "/ui";
  }

  return "/";
}

function NavigateToPlayground() {
  const { reasonerId } = useParams();
  return <Navigate to={`/playground/${reasonerId}`} replace />;
}

function AppContent() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route path="/" element={<RootRedirect />} />
        <Route path="/dashboard" element={<NewDashboardPage />} />
        <Route path="/settings" element={<NewSettingsPage />} />
        <Route path="/settings/observability-webhook" element={<Navigate to="/settings" replace />} />
        <Route path="/agents" element={<AgentsPage />} />
        <Route path="/agents/map" element={<AgentsMapPage />} />
        <Route path="/routes" element={<RoutesPage />} />
        <Route path="/routes/new" element={<RouteCreate />} />
        <Route path="/routes/:name" element={<RouteDetail />} />
        <Route path="/runs" element={<RunsLogPage />} />
        <Route path="/runs/compare" element={<ComparisonPage />} />
        <Route path="/runs/:runId" element={<RunDetailPage />} />
        <Route path="/logs" element={lazyPage(<LogsPage />)} />
        <Route path="/verify" element={<VerifyProvenancePage />} />
        <Route path="/playground" element={<PlaygroundPage />} />
        <Route path="/playground/:reasonerId" element={<PlaygroundPage />} />
        <Route path="/access" element={<AccessManagementPage />} />
        <Route path="/triggers" element={<TriggersPage />} />
        <Route path="/integrations" element={<IntegrationsPage />} />
        <Route path="/discovery" element={<DiscoveryPage />} />
        <Route path="/settings/ard" element={<Navigate to="/discovery" replace />} />

        {/* Old → New redirects */}
        <Route path="/executions" element={<Navigate to="/runs" replace />} />
        <Route path="/executions/:executionId" element={<Navigate to="/runs" replace />} />
        <Route path="/workflows" element={<Navigate to="/runs" replace />} />
        <Route path="/workflows/:workflowId" element={<Navigate to="/runs" replace />} />
        <Route path="/nodes" element={<Navigate to="/agents" replace />} />
        <Route path="/nodes/:nodeId" element={<NodeRedirect />} />
        <Route path="/reasoners/all" element={<Navigate to="/agents" replace />} />
        <Route path="/reasoners/:reasonerId" element={<NavigateToPlayground />} />
        <Route path="/identity/dids" element={<Navigate to="/settings" replace />} />
        <Route path="/identity/credentials" element={<Navigate to="/settings" replace />} />
        <Route path="/authorization" element={<Navigate to="/access" replace />} />
        <Route path="/packages" element={<Navigate to="/settings" replace />} />
      </Route>
    </Routes>
  );
}

function App() {
  const basename = getRouterBasename();

  return (
    <QueryClientProvider client={queryClient}>
      <ThemeProvider
        attribute="class"
        defaultTheme="dark"
        enableSystem
        disableTransitionOnChange
      >
        <ModeProvider>
          <NotificationProvider>
            <AuthProvider>
              <AuthGuard>
                <Router basename={basename}>
                  <ErrorBoundary>
                    <AppContent />
                  </ErrorBoundary>
                </Router>
              </AuthGuard>
            </AuthProvider>
          </NotificationProvider>
        </ModeProvider>
      </ThemeProvider>
    </QueryClientProvider>
  );
}

export default App;
