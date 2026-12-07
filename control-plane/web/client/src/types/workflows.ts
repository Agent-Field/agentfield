// Enhanced types for the new workflow-centric execution page

import type { CanonicalStatus } from "../utils/status";

export interface TriggerInfo {
  trigger_id: string;
  source_name: string;
  event_type: string;
  event_id: string;
  received_at: string;
  idempotency_key?: string;
  payload?: Record<string, unknown>;
}

export interface WorkflowSummary {
  run_id: string;
  workflow_id: string;
  root_execution_id?: string;
  root_error_category?: string;
  root_error_message?: string;
  /**
   * Status of the root execution row, which is the unit the user actually
   * controls via Pause/Resume/Cancel. The aggregate `status` field can
   * drift from this when in-flight children are still running after the
   * user pauses or cancels the root.
   */
  root_execution_status?: CanonicalStatus;
  status: CanonicalStatus;
  root_reasoner: string;
  current_task: string;
  total_executions: number;
  max_depth: number;
  started_at: string;
  latest_activity: string;
  completed_at?: string;
  duration_ms?: number;
  display_name: string;
  agent_id?: string;
  agent_name?: string;
  session_id?: string;
  actor_id?: string;
  status_counts: Record<string, number>;
  active_executions: number;
  terminal: boolean;
  trigger?: TriggerInfo;
  lineage?: RunLineageMetadata;
  golden?: GoldenRunMetadata;
  run_metadata?: RunMetadata;
}

export interface RunMetadataLink {
  label?: string;
  url: string;
}

/** Client-settable run identity: display name, labels and external links. */
export interface RunMetadata {
  display_name?: string;
  labels?: string[];
  links?: RunMetadataLink[];
  set_by?: string;
  updated_at?: string;
}

export interface RunLineageMetadata {
  kind?: string;
  source_run_id?: string;
  source_execution_id?: string;
  restarted_execution_id?: string;
  reuse?: string;
  scope?: string;
  /** Set on a source run once it is restarted. */
  restarted_as?: { run_id?: string; execution_id?: string; at?: string };
}

export interface GoldenRunMetadata {
  name?: string;
  tags?: string[];
  saved_by?: string;
  saved_at?: string;
}

export interface EnhancedExecution {
  execution_id: string;
  workflow_id: string;
  status: CanonicalStatus;
  task_name: string;
  workflow_name: string;
  agent_name: string;
  relative_time: string;
  duration_display: string;
  workflow_context?: string;
  started_at: string;
  completed_at?: string;
  duration_ms?: number;
  session_id?: string;
  actor_id?: string;
}

export interface ViewMode {
  id: "executions" | "workflows" | "sessions" | "agents";
  label: string;
  description: string;
  icon: string;
}

export interface ExecutionViewFilters {
  status?: string;
  agent?: string;
  workflow?: string;
  session?: string;
  timeRange?: string;
  search?: string;
}

export interface WorkflowsResponse {
  workflows: WorkflowSummary[];
  total_count: number;
  page: number;
  page_size: number;
  total_pages: number;
  has_more?: boolean;
}

export interface EnhancedExecutionsResponse {
  executions: EnhancedExecution[];
  total_count: number;
  page: number;
  page_size: number;
  total_pages: number;
  has_more?: boolean;
}

export interface ExecutionViewState {
  viewMode: ViewMode["id"];
  filters: ExecutionViewFilters;
  sortBy: string;
  sortOrder: "asc" | "desc";
  page: number;
  pageSize: number;
}

export interface WorkflowTimelineNode {
  workflow_id: string;
  execution_id: string;
  agent_node_id: string;
  reasoner_id: string;
  status: string;
  started_at: string;
  completed_at?: string;
  duration_ms?: number;
  parent_workflow_id?: string;
  parent_execution_id?: string;
  workflow_depth: number;
  agent_name?: string;
  task_name?: string;
  input_data?: Record<string, unknown> | null;
  output_data?: Record<string, unknown> | null;
  webhook_registered?: boolean;
  webhook_event_count?: number;
  webhook_success_count?: number;
  webhook_failure_count?: number;
  webhook_last_status?: string;
  webhook_last_error?: string;
  webhook_last_sent_at?: string;
  webhook_last_http_status?: number;
  notes?: {
    message: string;
    tags: string[];
    timestamp: string;
  }[];
}

export interface WorkflowDAGExternal {
  kind: "ard" | string;
  local_target?: string;
  provider?: string;
  entry_identifier?: string;
  adapter?: string;
  policy?: string;
  transport?: string;
  mode?: string;
  remote_run_id?: string;
  remote_execution_id?: string;
  remote_control_plane_url?: string;
}

export interface WorkflowDAGLightweightNode {
  execution_id: string;
  parent_execution_id?: string;
  agent_node_id: string;
  reasoner_id: string;
  status: string;
  status_reason?: string;
  reuse?: ExecutionReuseMetadata;
  started_at: string;
  completed_at?: string;
  duration_ms?: number;
  workflow_depth: number;
  external?: WorkflowDAGExternal;
  /** The agent node version that served this call (executions.agent_version); null when it was not recorded. */
  agent_version?: string | null;
}

export interface ExecutionReuseMetadata {
  hit: boolean;
  source_execution_id: string;
  source_run_id?: string;
}

/** Aggregated webhook deliveries for a run (from lightweight DAG). */
export interface WebhookRunSummary {
  steps_with_webhook: number;
  total_deliveries: number;
  failed_deliveries: number;
}

/** Latest failed webhook attempt for an execution (run strip + retry). */
export interface WebhookFailurePreview {
  execution_id: string;
  agent_node_id?: string;
  reasoner_id?: string;
  event_type?: string;
  http_status?: number | null;
  created_at?: string;
}

export interface WorkflowDAGLightweightResponse {
  root_workflow_id: string;
  workflow_status: string;
  workflow_name: string;
  session_id?: string;
  actor_id?: string;
  total_nodes: number;
  max_depth: number;
  timeline: WorkflowDAGLightweightNode[];
  mode: "lightweight";
  unique_agent_node_ids?: string[];
  /** Issuer DID from stored execution VCs for this workflow (server-issued), when present. */
  workflow_issuer_did?: string;
  webhook_summary?: WebhookRunSummary;
  /** Executions with a failed delivery (capped); for run-level retry / focus step. */
  webhook_failures?: WebhookFailurePreview[];
  trigger?: TriggerInfo;
  lineage?: RunLineageMetadata;
  golden?: GoldenRunMetadata;
  run_metadata?: RunMetadata;
}
