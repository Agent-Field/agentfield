import type { DashboardSummary, EnhancedDashboardResponse } from '../types/dashboard';
import { getGlobalApiKey } from './api';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api/ui/v1';

/**
 * Enhanced fetch wrapper with error handling, retry logic, and timeout support
 * Following the pattern from api.ts
 */
async function fetchWrapper<T>(url: string, options?: RequestInit & { timeout?: number }): Promise<T> {
  const { timeout = 10000, ...fetchOptions } = options || {};

  const headers = new Headers(fetchOptions.headers || {});
  const apiKey = getGlobalApiKey();
  if (apiKey) {
    headers.set('X-API-Key', apiKey);
  }

  // Create AbortController for timeout
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeout);

  try {
    // A path under /api/ is absolute (another API version); anything else is relative to the UI API.
    const target = url.startsWith('/api/') ? url : `${API_BASE_URL}${url}`;
    const response = await fetch(target, {
      ...fetchOptions,
      headers,
      signal: controller.signal,
    });

    clearTimeout(timeoutId);

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({
        message: 'Request failed with status ' + response.status
      }));

      throw new Error(errorData.message || `HTTP error! status: ${response.status}`);
    }

    return response.json() as Promise<T>;
  } catch (error) {
    clearTimeout(timeoutId);

    if (error instanceof Error && error.name === 'AbortError') {
      throw new Error(`Request timeout after ${timeout}ms`);
    }

    throw error;
  }
}

/**
 * Retry wrapper for dashboard operations with exponential backoff
 */
async function retryOperation<T>(
  operation: () => Promise<T>,
  maxRetries: number = 3,
  baseDelayMs: number = 1000
): Promise<T> {
  let lastError: Error;

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await operation();
    } catch (error) {
      lastError = error as Error;

      // Don't retry on last attempt
      if (attempt === maxRetries) {
        throw lastError;
      }

      // Calculate delay with exponential backoff
      const delay = baseDelayMs * Math.pow(2, attempt);
      await new Promise(resolve => setTimeout(resolve, delay));
    }
  }

  throw lastError!;
}

/**
 * Get dashboard summary data
 * GET /api/ui/v1/dashboard/summary
 */
export async function getDashboardSummary(): Promise<DashboardSummary> {
  return retryOperation(() =>
    fetchWrapper<DashboardSummary>('/dashboard/summary', {
      timeout: 8000 // 8 second timeout for dashboard data
    })
  );
}

/**
 * Get dashboard summary with manual retry control
 */
export async function getDashboardSummaryWithRetry(
  maxRetries: number = 3,
  baseDelayMs: number = 1000
): Promise<DashboardSummary> {
  return retryOperation(() =>
    fetchWrapper<DashboardSummary>('/dashboard/summary', {
      timeout: 8000
    }),
    maxRetries,
    baseDelayMs
  );
}

/**
 * Parameters for fetching enhanced dashboard data
 */
export interface EnhancedDashboardParams {
  preset?: '1h' | '24h' | '7d' | '30d' | 'custom';
  startTime?: string; // RFC3339 format
  endTime?: string;   // RFC3339 format
  compare?: boolean;
}

/**
 * Build query string from dashboard parameters
 */
function buildDashboardQueryString(params: EnhancedDashboardParams): string {
  const queryParams = new URLSearchParams();

  if (params.preset) {
    queryParams.set('preset', params.preset);
  }
  if (params.preset === 'custom' && params.startTime && params.endTime) {
    queryParams.set('start_time', params.startTime);
    queryParams.set('end_time', params.endTime);
  }
  if (params.compare) {
    queryParams.set('compare', 'true');
  }

  const queryString = queryParams.toString();
  return queryString ? `?${queryString}` : '';
}

/**
 * Get enhanced dashboard summary data
 * GET /api/ui/v1/dashboard/enhanced
 *
 * @param params - Optional parameters for time range and comparison
 */
export async function getEnhancedDashboardSummary(
  params: EnhancedDashboardParams = {}
): Promise<EnhancedDashboardResponse> {
  const queryString = buildDashboardQueryString(params);

  return retryOperation(() =>
    fetchWrapper<EnhancedDashboardResponse>(`/dashboard/enhanced${queryString}`, {
      timeout: 15000 // Slightly longer timeout for larger time ranges
    })
  );
}

/**
 * Trigger metrics for dashboard
 */
export interface TriggerMetrics {
  total_triggers: number;
  enabled_triggers: number;
  orphaned_triggers: number;
  events_24h: number;
  dispatch_success_24h: number;
  dispatch_failed_24h: number;
  dispatch_success_rate_24h: number;
  dlq_depth: number;
}

/**
 * Get trigger metrics
 * GET /api/v1/triggers/metrics
 */
export async function getTriggerMetrics(): Promise<TriggerMetrics> {
  return fetchWrapper<TriggerMetrics>('/api/v1/triggers/metrics', {
    timeout: 8000
  });
}

/** The Developer dashboard's windows. */
export type DevWindow = '24h' | '7d' | '30d';

export interface DevDashboardReasoner {
  agent: string;
  reasoner: string;
  version?: string;
  runs: number;
  failed: number;
  timed_out: number;
  last_run_at?: string;
  /** One cell per bucket of the window, oldest first. */
  cells: { runs: number; failed: number; p95_ms?: number }[];
  p50_ms: number | null;
  p95_ms: number | null;
  p99_ms: number | null;
  /** Share of runs under 1 s, 1–10 s, 10–60 s and over 60 s. */
  mix?: number[];
  sampled: number;
}

export interface DevDashboard {
  generated_at: string;
  window: DevWindow;
  from: string;
  to: string;
  bucket_seconds: number;
  source: 'rollup' | 'scan';
  exact: boolean;
  totals: {
    runs: number;
    failed: number;
    timed_out: number;
    running: number;
    oldest_running_at?: string;
    last_run_at?: string;
    reasoners: number;
    p50_ms?: number;
    p95_ms?: number;
    p99_ms?: number;
  };
  /** One point per bucket. Latency and in-flight are absent where nothing finished. */
  series: { start: string; runs: number; failed: number; p50_ms?: number; p95_ms?: number; p99_ms?: number; in_flight?: number }[];
  reasoners: DevDashboardReasoner[];
  stalls: { agent: string; reasoner: string; last_run_at: string; usual_per_hour: number; quiet_seconds: number }[];
  changes: { at: string; kind: 'stop' | 'spike' | 'register'; label: string }[];
  tags: string[];
  /** rollup: every finished run; sample: each reasoner's newest runs; none. */
  latency: 'rollup' | 'sample' | 'none';
  focus?: string;
  nodes: { id: string; version?: string; registered_at: string }[];
}

export interface DevDashboardScope {
  /** Omitted: the server picks the shortest window holding the newest run. */
  window?: DevWindow;
  agents?: string[];
  tags?: string[];
  /** agent/reasoner: narrows the charts and figures to one reasoner. */
  focus?: string;
}

function scopeParams(scope: DevDashboardScope): URLSearchParams {
  const p = new URLSearchParams({ window: scope.window ?? 'auto' });
  if (scope.agents?.length) p.set('agent', scope.agents.join(','));
  if (scope.tags?.length) p.set('tag', scope.tags.join(','));
  if (scope.focus) p.set('focus', scope.focus);
  return p;
}

/** Exact window totals, the runs series, the reasoner board and stalls, from the run-log rollup. */
export async function getDeveloperDashboard(scope: DevDashboardScope): Promise<DevDashboard> {
  return fetchWrapper<DevDashboard>(`/dashboard/developer?${scopeParams(scope)}`, { timeout: 15000 });
}

const API_V2_BASE_URL = import.meta.env.VITE_API_V2_BASE_URL || '/api/ui/v2';

/** One cause of failures: runs whose error reads the same once ids and numbers are masked. */
export interface FailureGroup {
  /** The cause's key; Runs filters by it (`cause=<id>`). */
  id: string;
  /** The masked message every run of the group shares. */
  cause: string;
  /** The newest run's real first line. */
  example: string;
  count: number;
  failed: number;
  timed_out: number;
  reasoners: { value: string; count: number }[];
  agents: { value: string; count: number }[];
  first_seen: string;
  last_seen: string;
  latest_run_id?: string;
  /** Failures in the 24 h before `to`, and in the 24 h before that. */
  last_24h: number;
  prev_24h: number;
  /** Failures per equal slice of [from, to), when asked with `bars`. */
  spark?: number[];
}

export interface FailureGroups {
  from: string;
  to: string;
  total: number;
  exact: boolean;
  groups: FailureGroup[];
}

/** Failures grouped by cause for a window (GET /api/ui/v2/run-log/failures). */
export async function getFailureGroups(params: { from: string; to: string; agents?: string[]; bars?: number }, signal?: AbortSignal): Promise<FailureGroups> {
  const p = new URLSearchParams({ from: params.from, to: params.to });
  if (params.bars) p.set('bars', String(params.bars));
  if (params.agents?.length) p.set('agent', params.agents.join(','));
  const headers = new Headers();
  const apiKey = getGlobalApiKey();
  if (apiKey) headers.set('X-API-Key', apiKey);
  const res = await fetch(`${API_V2_BASE_URL}/run-log/failures?${p}`, { headers, signal });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error || `HTTP ${res.status}`);
  }
  return res.json() as Promise<FailureGroups>;
}
