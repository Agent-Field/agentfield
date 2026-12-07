// @ts-nocheck
import React from "react";
import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

const routeState = vi.hoisted(() => ({
  path: "/dashboard",
  reasonerId: "planner-1",
}));

vi.mock("react-router", () => {
  const navigate = vi.fn();
  const ReactRouterDom = {
    BrowserRouter: ({ children }: React.PropsWithChildren) => <>{children}</>,
    Routes: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
    Route: ({
      element,
      children,
    }: React.PropsWithChildren<{ element?: React.ReactNode }>) => (
      <>
        {element}
        {children}
      </>
    ),
    Navigate: ({ to }: { to: string }) => <div>navigate:{to}</div>,
    Link: ({ children, to }: React.PropsWithChildren<{ to: string }>) => (
      <a href={to}>{children}</a>
    ),
    useParams: () => ({ reasonerId: routeState.reasonerId }),
    useNavigate: () => navigate,
    useLocation: () => ({ pathname: routeState.path, search: "", hash: "" }),
    useSearchParams: () => [new URLSearchParams(), vi.fn()],
  };
  return ReactRouterDom;
});

vi.mock("@tanstack/react-query", () => ({
  QueryClientProvider: ({ children }: React.PropsWithChildren) => <>{children}</>,
}));

vi.mock("@/components/theme-provider", () => ({
  ThemeProvider: ({ children }: React.PropsWithChildren) => <>{children}</>,
}));

vi.mock("@/contexts/ModeContext", () => ({
  ModeProvider: ({ children }: React.PropsWithChildren) => <>{children}</>,
}));

vi.mock("@/contexts/AuthContext", () => ({
  AuthProvider: ({ children }: React.PropsWithChildren) => <>{children}</>,
}));

vi.mock("@/components/AuthGuard", () => ({
  AuthGuard: ({ children }: React.PropsWithChildren) => <>{children}</>,
}));

vi.mock("@/components/ErrorBoundary", () => ({
  ErrorBoundary: ({ children }: React.PropsWithChildren) => <>{children}</>,
}));

vi.mock("@/components/ui/notification", () => ({
  NotificationProvider: ({ children }: React.PropsWithChildren) => <>{children}</>,
}));

vi.mock("@/lib/query-client", () => ({
  queryClient: {},
}));

vi.mock("@/components/AppLayout", () => ({
  AppLayout: () => <div>AppLayout</div>,
}));

vi.mock("@/components/RootRedirect", () => ({
  RootRedirect: () => <div>RootRedirect</div>,
}));

vi.mock("@/pages/NewDashboardPage", () => ({
  NewDashboardPage: () => <div>NewDashboardPage</div>,
}));

vi.mock("@/pages/NewSettingsPage", () => ({
  NewSettingsPage: () => <div>NewSettingsPage</div>,
}));

vi.mock("@/pages/AgentsPage", () => ({
  AgentsPage: () => <div>AgentsPage</div>,
}));

vi.mock("@/pages/AgentsMapPage", () => ({
  AgentsMapPage: () => <div>AgentsMapPage</div>,
}));

vi.mock("@/pages/routes/RoutesPage", () => ({
  RoutesPage: () => <div>RoutesPage</div>,
}));

vi.mock("@/pages/routes/RouteCreate", () => ({
  RouteCreate: () => <div>RouteCreate</div>,
}));

vi.mock("@/pages/routes/RouteDetail", () => ({
  RouteDetail: () => <div>RouteDetail</div>,
}));

vi.mock("@/pages/DiscoveryPage", () => ({
  DiscoveryPage: () => <div>DiscoveryPage</div>,
}));

vi.mock("@/pages/runLog/RunsLogPage", () => ({
  RunsLogPage: () => <div>RunsPage</div>,
}));

vi.mock("@/pages/RunDetailPage", () => ({
  RunDetailPage: () => <div>RunDetailPage</div>,
}));

vi.mock("@/pages/VerifyProvenancePage", () => ({
  VerifyProvenancePage: () => <div>VerifyProvenancePage</div>,
}));

vi.mock("@/pages/ComparisonPage", () => ({
  ComparisonPage: () => <div>ComparisonPage</div>,
}));

vi.mock("@/pages/PlaygroundPage", () => ({
  PlaygroundPage: () => <div>PlaygroundPage</div>,
}));

vi.mock("@/pages/AccessManagementPage", () => ({
  AccessManagementPage: () => <div>AccessManagementPage</div>,
}));

vi.mock("@/pages/TriggersPage", () => ({
  TriggersPage: () => <div>TriggersPage</div>,
}));

vi.mock("@/pages/IntegrationsPage", () => ({
  IntegrationsPage: () => <div>IntegrationsPage</div>,
}));

describe("App", () => {
  it("renders the routed application tree", async () => {
    const { default: App } = await import("@/App");
    render(<App />);

    expect(screen.getByText("AppLayout")).toBeInTheDocument();
    expect(screen.getByText("RootRedirect")).toBeInTheDocument();
    expect(screen.getByText("NewDashboardPage")).toBeInTheDocument();
    expect(screen.getByText("NewSettingsPage")).toBeInTheDocument();
    expect(screen.getByText("AgentsPage")).toBeInTheDocument();
    expect(screen.getByText("DiscoveryPage")).toBeInTheDocument();
    expect(screen.getByText("RunsPage")).toBeInTheDocument();
    expect(screen.getByText("RunDetailPage")).toBeInTheDocument();
    expect(screen.getByText("VerifyProvenancePage")).toBeInTheDocument();
    expect(screen.getByText("ComparisonPage")).toBeInTheDocument();
    expect(screen.getAllByText("PlaygroundPage").length).toBeGreaterThan(0);
    expect(screen.getByText("AccessManagementPage")).toBeInTheDocument();
    expect(screen.getAllByText("navigate:/runs").length).toBeGreaterThan(0);
    expect(screen.getAllByText("navigate:/agents").length).toBeGreaterThan(0);
    expect(screen.getAllByText("navigate:/settings").length).toBeGreaterThan(0);
    expect(screen.getAllByText("navigate:/access").length).toBeGreaterThan(0);
    expect(screen.getByText("navigate:/playground/planner-1")).toBeInTheDocument();
  });
});
