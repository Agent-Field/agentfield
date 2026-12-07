/* eslint-disable react-refresh/only-export-components --
 * Co-located provider + hooks; the provider must wrap the app shell.
 */
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  type ReactNode,
} from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useSSE } from "./useSSE";

export type SSESyncContextValue = {
  execConnected: boolean;
  nodeConnected: boolean;
  reasonerConnected: boolean;
  /** True when at least one control-plane SSE channel is connected */
  anyConnected: boolean;
  reconnecting: boolean;
  /** Manual refresh when SSE is down or user wants a full resync */
  refreshAllLiveQueries: () => void;
};

const defaultSSESync: SSESyncContextValue = {
  execConnected: false,
  nodeConnected: false,
  reasonerConnected: false,
  anyConnected: false,
  reconnecting: false,
  refreshAllLiveQueries: () => {},
};

const SSESyncContext = createContext<SSESyncContextValue>(defaultSSESync);

/**
 * Provides execution, node, and reasoner SSE streams plus shared connection state.
 * Mount once at the app shell (e.g. AppLayout).
 */
export function SSESyncProvider({ children }: { children: ReactNode }) {
  const value = useSSEQuerySyncCore();
  return (
    <SSESyncContext.Provider value={value}>{children}</SSESyncContext.Provider>
  );
}

export function useSSESync(): SSESyncContextValue {
  return useContext(SSESyncContext);
}

function shouldInvalidateForEvent(data: unknown): boolean {
  if (!data || typeof data !== "object") return true;

  const type = (data as Record<string, unknown>).type;
  return type !== "connected" && type !== "heartbeat";
}

/**
 * Live events are coalesced: a busy control plane emits several execution
 * events a second, and refetching the runs list, the dashboard and the open
 * run's graph on each one turned into a request storm in which every new
 * request cancelled the one in flight while the server still finished it.
 * Keys are collected and flushed at most once per interval; the first event
 * after a quiet spell flushes at once, so a single change still shows
 * immediately. An in-flight refetch is never cancelled.
 */
export const LIVE_REFRESH_INTERVAL_MS = 2000;

/**
 * How many times a key is held back because an on-screen query is mid-fetch
 * before it is refreshed anyway (5 x LIVE_REFRESH_INTERVAL_MS), so a query
 * that is always fetching cannot keep an event from showing.
 */
export const MAX_LIVE_REFRESH_DEFERRALS = 5;

function useCoalescedInvalidation() {
  const queryClient = useQueryClient();
  const pending = useRef(
    new Map<string, { queryKey: readonly unknown[]; deferrals: number }>(),
  );
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastFlush = useRef(0);

  const flush = useCallback(
    function flush() {
      timer.current = null;
      lastFlush.current = Date.now();
      const entries = [...pending.current.entries()];
      pending.current.clear();
      let deferred = false;
      for (const [id, entry] of entries) {
        // A refetch already in flight for an on-screen query may hold a
        // response read before this event. Invalidating now would reuse it
        // (cancelRefetch is off) and mark it fresh, and the event would never
        // show. Keep the key and look again next interval, when that fetch has
        // settled. Only active queries count: a request left running by a
        // filter the user has left must not hold the key.
        if (
          entry.deferrals < MAX_LIVE_REFRESH_DEFERRALS &&
          queryClient.isFetching({ queryKey: entry.queryKey, type: "active" }) > 0
        ) {
          pending.current.set(id, { ...entry, deferrals: entry.deferrals + 1 });
          deferred = true;
          continue;
        }
        void queryClient.invalidateQueries(
          { queryKey: entry.queryKey },
          { cancelRefetch: false },
        );
      }
      if (deferred) {
        timer.current = setTimeout(flush, LIVE_REFRESH_INTERVAL_MS);
      }
    },
    [queryClient],
  );

  const schedule = useCallback(
    (keys: ReadonlyArray<readonly unknown[]>) => {
      for (const key of keys) {
        const id = JSON.stringify(key);
        if (!pending.current.has(id)) {
          pending.current.set(id, { queryKey: key, deferrals: 0 });
        }
      }
      if (timer.current) return;
      const wait = LIVE_REFRESH_INTERVAL_MS - (Date.now() - lastFlush.current);
      if (wait <= 0) {
        flush();
        return;
      }
      timer.current = setTimeout(flush, wait);
    },
    [flush],
  );

  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current);
      timer.current = null;
    },
    [],
  );

  return schedule;
}

function useSSEQuerySyncCore(): SSESyncContextValue {
  const queryClient = useQueryClient();
  const invalidate = useCoalescedInvalidation();

  const {
    latestEvent: execEvent,
    connected: execConnected,
    reconnecting: execReconnecting,
  } = useSSE("/api/ui/v1/executions/events", {
    eventTypes: [
      "execution_completed",
      "execution_failed",
      "execution_started",
      "execution_updated",
      "execution_cancelled",
    ],
    autoReconnect: true,
    maxReconnectAttempts: 3,
    reconnectDelayMs: 3000,
    exponentialBackoff: true,
  });

  useEffect(() => {
    if (!execEvent) return;

    const data =
      execEvent.data && typeof execEvent.data === "object"
        ? (execEvent.data as Record<string, unknown>)
        : {};
    if (!shouldInvalidateForEvent(data)) return;

    const runId = (data.run_id ?? data.workflow_id) as string | undefined;
    const execId = data.execution_id as string | undefined;
    const keys: (readonly unknown[])[] = [["runs"], ["dashboard-summary"]];
    if (runId) keys.push(["run-dag", runId]);
    if (execId) keys.push(["step-detail", execId]);
    invalidate(keys);
  }, [execEvent, invalidate]);

  const {
    latestEvent: nodeEvent,
    connected: nodeConnected,
    reconnecting: nodeReconnecting,
  // Node and reasoner SSE streams are disabled to stay within the browser's
  // HTTP/1.1 per-origin connection limit (6).  Three always-on EventSource
  // connections leave too few slots for API data fetches, causing the UI to
  // hang.  The queries already include adaptive polling fallback when SSE is
  // unavailable, so agent/reasoner updates arrive within a few seconds.
  } = useSSE(null, {
    eventTypes: [
      "node_online",
      "node_offline",
      "node_health_changed",
      "node_unified_status_changed",
      "node_registered",
      "node_removed",
    ],
    autoReconnect: true,
    maxReconnectAttempts: 3,
    reconnectDelayMs: 3000,
    exponentialBackoff: true,
  });

  useEffect(() => {
    if (!nodeEvent) return;

    if (!shouldInvalidateForEvent(nodeEvent.data)) return;

    invalidate([["agents"], ["reasoners"]]);
  }, [nodeEvent, invalidate]);

  const {
    latestEvent: reasonerEvent,
    connected: reasonerConnected,
    reconnecting: reasonerReconnecting,
  } = useSSE(null, {
    autoReconnect: true,
    maxReconnectAttempts: 3,
    reconnectDelayMs: 3000,
    exponentialBackoff: true,
  });

  useEffect(() => {
    if (!reasonerEvent) return;
    const data =
      reasonerEvent.data && typeof reasonerEvent.data === "object"
        ? (reasonerEvent.data as Record<string, unknown>)
        : {};
    if (!shouldInvalidateForEvent(data)) return;
    invalidate([["reasoners"]]);
  }, [reasonerEvent, invalidate]);

  const refreshAllLiveQueries = useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: ["runs"] });
    void queryClient.invalidateQueries({ queryKey: ["agents"] });
    void queryClient.invalidateQueries({ queryKey: ["reasoners"] });
    void queryClient.invalidateQueries({ queryKey: ["dashboard-summary"] });
    void queryClient.invalidateQueries({ queryKey: ["run-dag"] });
    void queryClient.invalidateQueries({ queryKey: ["step-detail"] });
    void queryClient.invalidateQueries({ queryKey: ["llm-health"] });
    void queryClient.invalidateQueries({ queryKey: ["queue-status"] });
  }, [queryClient]);

  return useMemo(
    () => ({
      execConnected,
      nodeConnected,
      reasonerConnected,
      anyConnected: execConnected || nodeConnected || reasonerConnected,
      reconnecting:
        execReconnecting || nodeReconnecting || reasonerReconnecting,
      refreshAllLiveQueries,
    }),
    [
      execConnected,
      nodeConnected,
      reasonerConnected,
      execReconnecting,
      nodeReconnecting,
      reasonerReconnecting,
      refreshAllLiveQueries,
    ],
  );
}
