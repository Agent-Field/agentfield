/**
 * Renders a page against a stubbed network. A test answers each path it cares
 * about with `routes` (a body, an error, an empty list); anything else is a
 * 404. It reads the requests the page made from `calls`.
 */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter, Route, Routes, useLocation } from "react-router";
import { vi } from "vitest";

import { NotificationProvider } from "@/components/ui/notification";
import { TooltipProvider } from "@/components/ui/tooltip";
import { AuthProvider } from "@/contexts/AuthContext";

export type Answer = { status: number; body?: unknown } | unknown;

export interface StubCall {
  url: string;
  path: string;
  method: string;
  body: unknown;
}

/** A route answer: a value (served as 200 JSON), `{status, body}`, or a function of the call. */
export type RouteAnswer = Answer | ((call: StubCall) => Answer);

export function status(code: number, body: unknown = {}) {
  return { __status: code, body };
}

function isStatus(a: unknown): a is { __status: number; body: unknown } {
  return typeof a === "object" && a !== null && "__status" in a;
}

const json = (code: number, body: unknown) =>
  new Response(code === 204 ? null : JSON.stringify(body ?? null), {
    status: code,
    headers: { "Content-Type": "application/json" },
  });

/**
 * Stub `fetch`. `routes` keys are matched against the path after
 * `/api/ui/v1` or `/api/v1`, first as an exact path without query, then as a prefix ending in `*`.
 */
export function stubNetwork(routes: Record<string, RouteAnswer> = {}) {
  const calls: StubCall[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const rel = url.replace(/^https?:\/\/[^/]+/, "").replace(/^\/api\/ui\/v1/, "").replace(/^\/api\/v1/, "");
    const [path] = rel.split("?");
    const method = (init?.method ?? "GET").toUpperCase();
    let body: unknown = undefined;
    if (typeof init?.body === "string") {
      try {
        body = JSON.parse(init.body);
      } catch {
        body = init.body;
      }
    }
    const call = { url: rel, path: path!, method, body };
    calls.push(call);

    const key =
      (`${method} ${path}` in routes && `${method} ${path}`) ||
      (path! in routes && path!) ||
      Object.keys(routes).find((k) => k.endsWith("*") && (k.includes(" ") ? `${method} ${rel}` : rel).startsWith(k.slice(0, -1)));
    if (key) {
      let answer = routes[key];
      if (typeof answer === "function") answer = (answer as (c: StubCall) => Answer)(call);
      if (isStatus(answer)) return json(answer.__status, answer.body);
      return json(200, answer);
    }
    return json(404, { error: `no stub for ${method} ${rel}` });
  });
  vi.stubGlobal("fetch", fetchMock);
  return { calls, fetchMock };
}

/** jsdom has no layout; charts and flows only need the observer to exist. */
class NoLayoutObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}

export function renderAt(element: ReactElement, { path = "/", at = path }: { path?: string; at?: string } = {}) {
  if (typeof globalThis.ResizeObserver === "undefined") vi.stubGlobal("ResizeObserver", NoLayoutObserver);
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: 0 }, mutations: { retry: false } },
  });
  return {
    client,
    ...render(
      <QueryClientProvider client={client}>
        <AuthProvider>
          <TooltipProvider>
            <NotificationProvider>
              <MemoryRouter initialEntries={[at]}>
                <Routes>
                  <Route path={path} element={element} />
                  <Route path="*" element={<Elsewhere />} />
                </Routes>
              </MemoryRouter>
            </NotificationProvider>
          </TooltipProvider>
        </AuthProvider>
      </QueryClientProvider>,
    ),
  };
}

/** Where a page navigated to, when it left its own route. */
function Elsewhere() {
  const loc = useLocation();
  return <div data-testid="elsewhere">{`${loc.pathname}${loc.search}`}</div>;
}
