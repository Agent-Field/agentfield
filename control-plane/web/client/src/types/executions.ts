import type { CanonicalStatus } from "../utils/status";

export type { CanonicalStatus };

export interface ExecutionSummary {
  id: number;
  execution_id: string;
  workflow_id: string;
  session_id?: string;
  agent_node_id: string;
  reasoner_id: string;
  status: CanonicalStatus;
  duration_ms: number;
  input_size: number;
  output_size: number;
  error_message?: string;
  error_category?: string;
  created_at: string;
  // Computed fields for frontend compatibility
  started_at?: string;
  completed_at?: string;
  workflow_name?: string;
  workflow_tags?: string[];
}

export interface GroupedExecutionSummary {
  group_key: string;
  group_label: string;
  count: number;
  total_duration_ms: number;
  avg_duration_ms: number;
  status_summary: Record<string, number>;
  latest_execution: string;
  executions: ExecutionSummary[];
}

export interface ExecutionFilters {
  agent_node_id?: string;
  workflow_id?: string;
  session_id?: string;
  actor_id?: string;
  status?: string;
  start_time?: string;
  end_time?: string;
  search?: string;
  page: number;
  page_size: number;
}

export interface ExecutionGrouping {
  group_by: "none" | "workflow" | "session" | "actor" | "agent" | "status";
  sort_by: "time" | "duration" | "status";
  sort_order: "asc" | "desc";
}

export interface PaginatedExecutions {
  executions: ExecutionSummary[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  // Computed fields for frontend compatibility
  total_count?: number;
  has_next?: boolean;
  has_prev?: boolean;
}

export interface GroupedExecutions {
  groups: GroupedExecutionSummary[];
  total_count: number;
  page: number;
  page_size: number;
  total_pages: number;
  has_next: boolean;
  has_prev: boolean;
}

export interface ExecutionStats {
  total_executions: number;
  successful_count: number;
  failed_count: number;
  running_count: number;
  average_duration_ms: number;
  executions_by_status: Record<string, number>;
  executions_by_agent: Record<string, number>;
  // Computed fields for frontend compatibility
  successful_executions?: number;
  failed_executions?: number;
  running_executions?: number;
}

export interface ExecutionEvent {
  type: "execution_started" | "execution_completed" | "execution_failed" | "execution_waiting" | "execution_approval_resolved" | "execution_updated";
  execution: ExecutionSummary;
  timestamp: string;
}

export interface ExecutionLogEntry {
  event_id: number;
  execution_id: string;
  workflow_id: string;
  run_id?: string;
  root_workflow_id?: string;
  parent_execution_id?: string;
  seq: number;
  agent_node_id: string;
  reasoner_id?: string;
  level: string;
  source: string;
  event_type?: string;
  message: string;
  attributes?: Record<string, unknown> | unknown[] | string | number | boolean | null;
  system_generated?: boolean;
  sdk_language?: string;
  attempt?: number;
  span_id?: string;
  step_id?: string;
  error_category?: string;
  ts: string;
  recorded_at: string;
}

export interface ExecutionLogsResponse {
  entries: ExecutionLogEntry[];
}

export interface WorkflowExecution {
  id: number;
  workflow_id: string;
  execution_id: string;
  agentfield_request_id: string;
  session_id?: string;
  actor_id?: string;
  agent_node_id: string;
  parent_workflow_id?: string;
  root_workflow_id?: string;
  workflow_depth: number;
  reasoner_id: string;
  input_data: any;
  output_data: any;
  input_size: number;
  output_size: number;
  input_uri?: string | null;
  result_uri?: string | null;
  workflow_name?: string;
  workflow_tags: string[];
  status: CanonicalStatus;
  status_reason?: string;
  started_at: string;
  completed_at?: string;
  duration_ms?: number;
  error_message?: string;
  error_category?: string;
  retry_count: number;
  approval_request_id?: string;
  approval_request_url?: string;
  approval_status?: string;
  approval_response?: string;
  approval_requested_at?: string;
  approval_responded_at?: string;
  created_at: string;
  updated_at: string;
  notes?: ExecutionNote[];
  webhook_registered?: boolean;
  webhook_events?: ExecutionWebhookEvent[];
  /** From execution_vcs when VC/DID is enabled */
  caller_did?: string;
  target_did?: string;
  input_hash?: string;
  output_hash?: string;
  /** Spend and tokens the call reported, when it reported them. */
  cost?: number;
  total_tokens?: number;
  /** The node instance that ran the call. */
  instance_id?: string;
}

// Import ExecutionNote type
export interface ExecutionNote {
  message: string;
  tags: string[];
  timestamp: string;
}

export interface ExecutionWebhookEvent {
  id: number;
  execution_id: string;
  event_type: string;
  status: string;
  http_status?: number;
  payload?: any;
  response_body?: string | null;
  error_message?: string | null;
  created_at: string;
}
