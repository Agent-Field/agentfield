package storage

import "time"

type ExecutionRecordModel struct {
	ID                     int64      `gorm:"column:id;primaryKey;autoIncrement"`
	ExecutionID            string     `gorm:"column:execution_id;not null;uniqueIndex"`
	RunID                  string     `gorm:"column:run_id;not null;index"`
	ParentExecutionID      *string    `gorm:"column:parent_execution_id;index"`
	AgentNodeID            string     `gorm:"column:agent_node_id;not null;index;index:idx_executions_agent_instance,priority:1"`
	InstanceID             string     `gorm:"column:instance_id;index:idx_executions_agent_instance,priority:2"`
	RestartedAsExecutionID *string    `gorm:"column:restarted_as_execution_id"`
	ReasonerID             string     `gorm:"column:reasoner_id;not null;index"`
	NodeID                 string     `gorm:"column:node_id;not null;index"`
	CallerDID              string     `gorm:"column:caller_did;not null;default:''"`
	Status                 string     `gorm:"column:status;not null;index"`
	StatusReason           *string    `gorm:"column:status_reason"`
	InputPayload           []byte     `gorm:"column:input_payload"`
	ResultPayload          []byte     `gorm:"column:result_payload"`
	ErrorMessage           *string    `gorm:"column:error_message"`
	InputURI               *string    `gorm:"column:input_uri"`
	ResultURI              *string    `gorm:"column:result_uri"`
	SessionID              *string    `gorm:"column:session_id;index"`
	ActorID                *string    `gorm:"column:actor_id;index"`
	StartedAt              time.Time  `gorm:"column:started_at;not null;index"`
	CompletedAt            *time.Time `gorm:"column:completed_at"`
	DurationMS             *int64     `gorm:"column:duration_ms"`
	Notes                  string     `gorm:"column:notes;default:'[]'"`
	CreatedAt              time.Time  `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt              time.Time  `gorm:"column:updated_at;autoUpdateTime"`
}

func (ExecutionRecordModel) TableName() string { return "executions" }

type AgentExecutionModel struct {
	ID           int64     `gorm:"column:id;primaryKey;autoIncrement"`
	WorkflowID   string    `gorm:"column:workflow_id;not null;index"`
	SessionID    *string   `gorm:"column:session_id;index"`
	AgentNodeID  string    `gorm:"column:agent_node_id;not null;index"`
	ReasonerID   string    `gorm:"column:reasoner_id;not null;index"`
	InputData    []byte    `gorm:"column:input_data"`
	OutputData   []byte    `gorm:"column:output_data"`
	InputSize    int       `gorm:"column:input_size"`
	OutputSize   int       `gorm:"column:output_size"`
	DurationMS   int       `gorm:"column:duration_ms;not null"`
	Status       string    `gorm:"column:status;not null;index"`
	ErrorMessage *string   `gorm:"column:error_message"`
	UserID       *string   `gorm:"column:user_id"`
	TeamID       *string   `gorm:"column:team_id"`
	Metadata     []byte    `gorm:"column:metadata"`
	CreatedAt    time.Time `gorm:"column:created_at;autoCreateTime"`
}

func (AgentExecutionModel) TableName() string { return "agent_executions" }

type AgentNodeModel struct {
	ID                  string     `gorm:"column:id;primaryKey"`
	Version             string     `gorm:"column:version;primaryKey;not null;default:''"`
	GroupID             string     `gorm:"column:group_id;not null;default:'';index"`
	TeamID              string     `gorm:"column:team_id;not null;index"`
	BaseURL             string     `gorm:"column:base_url;not null"`
	TrafficWeight       int        `gorm:"column:traffic_weight;not null;default:100"`
	DeploymentType      string     `gorm:"column:deployment_type;default:'long_running';index"`
	InvocationURL       *string    `gorm:"column:invocation_url"`
	Reasoners           []byte     `gorm:"column:reasoners"`
	Skills              []byte     `gorm:"column:skills"`
	CommunicationConfig []byte     `gorm:"column:communication_config"`
	HealthStatus        string     `gorm:"column:health_status;not null;index"`
	LifecycleStatus     string     `gorm:"column:lifecycle_status;default:'starting';index"`
	LastHeartbeat       *time.Time `gorm:"column:last_heartbeat"`
	RegisteredAt        time.Time  `gorm:"column:registered_at;autoCreateTime"`
	Features            []byte     `gorm:"column:features"`
	Metadata            []byte     `gorm:"column:metadata"`
	ProposedTags        []byte     `gorm:"column:proposed_tags"`
	ApprovedTags        []byte     `gorm:"column:approved_tags"`
	// InstanceID is a per-process identifier emitted by the SDK on every
	// startup. A change in this value across registrations is the signal the
	// control plane uses to fail orphaned in-flight executions.
	InstanceID string `gorm:"column:instance_id;default:''"`
}

func (AgentNodeModel) TableName() string { return "agent_nodes" }

type AgentConfigurationModel struct {
	ID              int64     `gorm:"column:id;primaryKey;autoIncrement"`
	AgentID         string    `gorm:"column:agent_id;not null;index:idx_agent_config_agent_package,priority:1"`
	PackageID       string    `gorm:"column:package_id;not null;index:idx_agent_config_agent_package,priority:2"`
	Configuration   []byte    `gorm:"column:configuration;not null"`
	EncryptedFields []byte    `gorm:"column:encrypted_fields"`
	Status          string    `gorm:"column:status;not null"`
	Version         int       `gorm:"column:version;not null;default:1"`
	CreatedAt       time.Time `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt       time.Time `gorm:"column:updated_at;autoUpdateTime"`
	CreatedBy       *string   `gorm:"column:created_by"`
	UpdatedBy       *string   `gorm:"column:updated_by"`
}

func (AgentConfigurationModel) TableName() string { return "agent_configurations" }

type AgentPackageModel struct {
	ID                  string    `gorm:"column:id;primaryKey"`
	Name                string    `gorm:"column:name;not null"`
	Version             string    `gorm:"column:version;not null"`
	Description         *string   `gorm:"column:description"`
	Author              *string   `gorm:"column:author"`
	Repository          *string   `gorm:"column:repository"`
	InstallPath         string    `gorm:"column:install_path;not null"`
	ConfigurationSchema []byte    `gorm:"column:configuration_schema"`
	Status              string    `gorm:"column:status;not null"`
	ConfigurationStatus string    `gorm:"column:configuration_status;not null"`
	InstalledAt         time.Time `gorm:"column:installed_at;autoCreateTime"`
	UpdatedAt           time.Time `gorm:"column:updated_at;autoUpdateTime"`
	Metadata            []byte    `gorm:"column:metadata"`
}

func (AgentPackageModel) TableName() string { return "agent_packages" }

type WorkflowExecutionModel struct {
	ID                     int64      `gorm:"column:id;primaryKey;autoIncrement"`
	WorkflowID             string     `gorm:"column:workflow_id;not null;index;index:idx_workflow_executions_workflow_status,priority:1"`
	ExecutionID            string     `gorm:"column:execution_id;not null;uniqueIndex"`
	AgentFieldRequestID    string     `gorm:"column:agentfield_request_id;not null;index"`
	RunID                  *string    `gorm:"column:run_id;index"`
	SessionID              *string    `gorm:"column:session_id;index;index:idx_workflow_executions_session_status,priority:1;index:idx_workflow_executions_session_status_time,priority:1;index:idx_workflow_executions_session_time,priority:1"`
	ActorID                *string    `gorm:"column:actor_id;index;index:idx_workflow_executions_actor_status,priority:1;index:idx_workflow_executions_actor_status_time,priority:1;index:idx_workflow_executions_actor_time,priority:1"`
	AgentNodeID            string     `gorm:"column:agent_node_id;not null;index;index:idx_workflow_executions_agent_node_status,priority:1;index:idx_workflow_executions_agent_status_time,priority:1;index:idx_workflow_executions_agent_instance,priority:1"`
	InstanceID             string     `gorm:"column:instance_id;index:idx_workflow_executions_agent_instance,priority:2"`
	RestartedAsExecutionID *string    `gorm:"column:restarted_as_execution_id"`
	ParentWorkflowID       *string    `gorm:"column:parent_workflow_id;index"`
	ParentExecutionID      *string    `gorm:"column:parent_execution_id;index"`
	RootWorkflowID         *string    `gorm:"column:root_workflow_id;index"`
	WorkflowDepth          int        `gorm:"column:workflow_depth;default:0"`
	ReasonerID             string     `gorm:"column:reasoner_id;not null"`
	InputData              []byte     `gorm:"column:input_data"`
	OutputData             []byte     `gorm:"column:output_data"`
	InputSize              int        `gorm:"column:input_size"`
	OutputSize             int        `gorm:"column:output_size"`
	WorkflowName           *string    `gorm:"column:workflow_name"`
	WorkflowTags           string     `gorm:"column:workflow_tags"`
	Status                 string     `gorm:"column:status;not null;index;index:idx_workflow_executions_agent_node_status,priority:2;index:idx_workflow_executions_session_status,priority:2;index:idx_workflow_executions_actor_status,priority:2;index:idx_workflow_executions_workflow_status,priority:2;index:idx_workflow_executions_status_time,priority:1;index:idx_workflow_executions_session_status_time,priority:2;index:idx_workflow_executions_actor_status_time,priority:2;index:idx_workflow_executions_agent_status_time,priority:2"`
	StartedAt              time.Time  `gorm:"column:started_at;not null;index;index:idx_workflow_executions_status_time,priority:2;index:idx_workflow_executions_session_status_time,priority:3;index:idx_workflow_executions_actor_status_time,priority:3;index:idx_workflow_executions_agent_status_time,priority:3;index:idx_workflow_executions_session_time,priority:2;index:idx_workflow_executions_actor_time,priority:2"`
	CompletedAt            *time.Time `gorm:"column:completed_at"`
	DurationMS             int        `gorm:"column:duration_ms"`
	StateVersion           int        `gorm:"column:state_version;not null;default:0"`
	LastEventSequence      int        `gorm:"column:last_event_sequence;not null;default:0"`
	ActiveChildren         int        `gorm:"column:active_children;not null;default:0"`
	PendingChildren        int        `gorm:"column:pending_children;not null;default:0"`
	PendingTerminalStatus  *string    `gorm:"column:pending_terminal_status"`
	StatusReason           *string    `gorm:"column:status_reason"`
	LeaseOwner             *string    `gorm:"column:lease_owner"`
	LeaseExpiresAt         *time.Time `gorm:"column:lease_expires_at"`
	ErrorMessage           *string    `gorm:"column:error_message"`
	RetryCount             int        `gorm:"column:retry_count;default:0"`
	ApprovalRequestID      *string    `gorm:"column:approval_request_id;index:idx_workflow_executions_approval_request_id"`
	ApprovalRequestURL     *string    `gorm:"column:approval_request_url"`
	ApprovalStatus         *string    `gorm:"column:approval_status"`
	ApprovalResponse       *string    `gorm:"column:approval_response"`
	ApprovalRequestedAt    *time.Time `gorm:"column:approval_requested_at"`
	ApprovalRespondedAt    *time.Time `gorm:"column:approval_responded_at"`
	ApprovalCallbackURL    *string    `gorm:"column:approval_callback_url"`
	ApprovalExpiresAt      *time.Time `gorm:"column:approval_expires_at"`
	Notes                  string     `gorm:"column:notes;default:'[]'"`
	CreatedAt              time.Time  `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt              time.Time  `gorm:"column:updated_at;autoUpdateTime"`
}

func (WorkflowExecutionModel) TableName() string { return "workflow_executions" }

type WorkflowExecutionEventModel struct {
	EventID           int64     `gorm:"column:event_id;primaryKey;autoIncrement"`
	ExecutionID       string    `gorm:"column:execution_id;not null;index:idx_workflow_exec_events_execution,priority:1"`
	WorkflowID        string    `gorm:"column:workflow_id;not null"`
	RunID             *string   `gorm:"column:run_id;index:idx_workflow_exec_events_run,priority:1"`
	ParentExecutionID *string   `gorm:"column:parent_execution_id"`
	Sequence          int64     `gorm:"column:sequence;not null;index:idx_workflow_exec_events_execution,priority:2"`
	PreviousSequence  int64     `gorm:"column:previous_sequence;not null;default:0"`
	EventType         string    `gorm:"column:event_type;not null"`
	Status            *string   `gorm:"column:status"`
	StatusReason      *string   `gorm:"column:status_reason"`
	Payload           string    `gorm:"column:payload;default:'{}'"`
	EmittedAt         time.Time `gorm:"column:emitted_at;not null"`
	RecordedAt        time.Time `gorm:"column:recorded_at;autoCreateTime"`
}

func (WorkflowExecutionEventModel) TableName() string { return "workflow_execution_events" }

type ExecutionLogEntryModel struct {
	EventID           int64     `gorm:"column:event_id;primaryKey;autoIncrement"`
	ExecutionID       string    `gorm:"column:execution_id;not null;index:idx_execution_logs_execution,priority:1"`
	WorkflowID        string    `gorm:"column:workflow_id;not null;index"`
	RunID             *string   `gorm:"column:run_id;index"`
	RootWorkflowID    *string   `gorm:"column:root_workflow_id;index"`
	ParentExecutionID *string   `gorm:"column:parent_execution_id;index"`
	Sequence          int64     `gorm:"column:sequence;not null;index:idx_execution_logs_execution,priority:2"`
	AgentNodeID       string    `gorm:"column:agent_node_id;not null;index"`
	ReasonerID        *string   `gorm:"column:reasoner_id;index"`
	Level             string    `gorm:"column:level;not null;index"`
	Source            string    `gorm:"column:source;not null;index"`
	EventType         *string   `gorm:"column:event_type;index"`
	Message           string    `gorm:"column:message;not null"`
	Attributes        string    `gorm:"column:attributes;default:'{}'"`
	SystemGenerated   bool      `gorm:"column:system_generated;not null;default:false"`
	SDKLanguage       *string   `gorm:"column:sdk_language;index"`
	Attempt           *int      `gorm:"column:attempt"`
	SpanID            *string   `gorm:"column:span_id;index"`
	StepID            *string   `gorm:"column:step_id;index"`
	ErrorCategory     *string   `gorm:"column:error_category;index"`
	EmittedAt         time.Time `gorm:"column:emitted_at;not null;index"`
	RecordedAt        time.Time `gorm:"column:recorded_at;autoCreateTime"`
}

func (ExecutionLogEntryModel) TableName() string { return "execution_logs" }

type WorkflowRunEventModel struct {
	EventID          int64     `gorm:"column:event_id;primaryKey;autoIncrement"`
	RunID            string    `gorm:"column:run_id;not null;index:idx_workflow_run_events_run,priority:1"`
	Sequence         int64     `gorm:"column:sequence;not null;index:idx_workflow_run_events_run,priority:2"`
	PreviousSequence int64     `gorm:"column:previous_sequence;not null;default:0"`
	EventType        string    `gorm:"column:event_type;not null"`
	Status           *string   `gorm:"column:status"`
	StatusReason     *string   `gorm:"column:status_reason"`
	Payload          string    `gorm:"column:payload;default:'{}'"`
	EmittedAt        time.Time `gorm:"column:emitted_at;not null"`
	RecordedAt       time.Time `gorm:"column:recorded_at;autoCreateTime"`
}

func (WorkflowRunEventModel) TableName() string { return "workflow_run_events" }

type WorkflowRunModel struct {
	RunID             string     `gorm:"column:run_id;primaryKey"`
	RootWorkflowID    string     `gorm:"column:root_workflow_id;not null;index"`
	RootExecutionID   *string    `gorm:"column:root_execution_id"`
	Status            string     `gorm:"column:status;not null;default:'pending';index"`
	TotalSteps        int        `gorm:"column:total_steps;not null;default:0"`
	CompletedSteps    int        `gorm:"column:completed_steps;not null;default:0"`
	FailedSteps       int        `gorm:"column:failed_steps;not null;default:0"`
	StateVersion      int64      `gorm:"column:state_version;not null;default:0"`
	LastEventSequence int64      `gorm:"column:last_event_sequence;not null;default:0"`
	Metadata          []byte     `gorm:"column:metadata;default:'{}'"`
	CreatedAt         time.Time  `gorm:"column:created_at;autoCreateTime;index"`
	UpdatedAt         time.Time  `gorm:"column:updated_at;autoUpdateTime;index"`
	CompletedAt       *time.Time `gorm:"column:completed_at;index"`
}

func (WorkflowRunModel) TableName() string { return "workflow_runs" }

type WorkflowStepModel struct {
	StepID       string     `gorm:"column:step_id;primaryKey"`
	RunID        string     `gorm:"column:run_id;not null;index;index:idx_workflow_steps_run_execution,priority:1;index:idx_workflow_steps_run_status,priority:1;index:idx_workflow_steps_run_priority,priority:1"`
	ParentStepID *string    `gorm:"column:parent_step_id;index"`
	ExecutionID  *string    `gorm:"column:execution_id;index:idx_workflow_steps_run_execution,priority:2"`
	AgentNodeID  *string    `gorm:"column:agent_node_id;index;index:idx_workflow_steps_agent_not_before,priority:1"`
	Target       *string    `gorm:"column:target"`
	Status       string     `gorm:"column:status;not null;default:'pending';index;index:idx_workflow_steps_run_status,priority:2;index:idx_workflow_steps_status_not_before,priority:1;index:idx_workflow_steps_agent_not_before,priority:2"`
	Attempt      int        `gorm:"column:attempt;not null;default:0"`
	Priority     int        `gorm:"column:priority;not null;default:0;index:idx_workflow_steps_run_priority,priority:2"`
	NotBefore    time.Time  `gorm:"column:not_before;not null;index:idx_workflow_steps_status_not_before,priority:2;index:idx_workflow_steps_agent_not_before,priority:3;index:idx_workflow_steps_run_priority,priority:3"`
	InputURI     *string    `gorm:"column:input_uri"`
	ResultURI    *string    `gorm:"column:result_uri"`
	ErrorMessage *string    `gorm:"column:error_message"`
	Metadata     []byte     `gorm:"column:metadata;default:'{}'"`
	StartedAt    *time.Time `gorm:"column:started_at"`
	CompletedAt  *time.Time `gorm:"column:completed_at"`
	LeasedAt     *time.Time `gorm:"column:leased_at"`
	LeaseTimeout *time.Time `gorm:"column:lease_timeout"`
	CreatedAt    time.Time  `gorm:"column:created_at;autoCreateTime;index"`
	UpdatedAt    time.Time  `gorm:"column:updated_at;autoUpdateTime;index"`
}

func (WorkflowStepModel) TableName() string { return "workflow_steps" }

type WorkflowModel struct {
	WorkflowID           string     `gorm:"column:workflow_id;primaryKey"`
	WorkflowName         *string    `gorm:"column:workflow_name"`
	WorkflowTags         string     `gorm:"column:workflow_tags"`
	SessionID            *string    `gorm:"column:session_id;index"`
	ActorID              *string    `gorm:"column:actor_id;index"`
	ParentWorkflowID     *string    `gorm:"column:parent_workflow_id"`
	ParentExecutionID    *string    `gorm:"column:parent_execution_id"`
	RootWorkflowID       *string    `gorm:"column:root_workflow_id"`
	WorkflowDepth        int        `gorm:"column:workflow_depth;default:0"`
	TotalExecutions      int        `gorm:"column:total_executions;default:0"`
	SuccessfulExecutions int        `gorm:"column:successful_executions;default:0"`
	FailedExecutions     int        `gorm:"column:failed_executions;default:0"`
	TotalDurationMS      int        `gorm:"column:total_duration_ms;default:0"`
	Status               string     `gorm:"column:status;not null"`
	StartedAt            time.Time  `gorm:"column:started_at;not null"`
	CompletedAt          *time.Time `gorm:"column:completed_at"`
	CreatedAt            time.Time  `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt            time.Time  `gorm:"column:updated_at;autoUpdateTime"`
}

func (WorkflowModel) TableName() string { return "workflows" }

type SessionModel struct {
	SessionID       string    `gorm:"column:session_id;primaryKey"`
	ActorID         *string   `gorm:"column:actor_id;index"`
	SessionName     *string   `gorm:"column:session_name"`
	ParentSessionID *string   `gorm:"column:parent_session_id"`
	RootSessionID   *string   `gorm:"column:root_session_id;index"`
	TotalWorkflows  int       `gorm:"column:total_workflows;default:0"`
	TotalExecutions int       `gorm:"column:total_executions;default:0"`
	TotalDurationMS int       `gorm:"column:total_duration_ms;default:0"`
	StartedAt       time.Time `gorm:"column:started_at;not null"`
	LastActivityAt  time.Time `gorm:"column:last_activity_at;not null"`
	CreatedAt       time.Time `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt       time.Time `gorm:"column:updated_at;autoUpdateTime"`
}

func (SessionModel) TableName() string { return "sessions" }

type DIDRegistryModel struct {
	AgentFieldServerID  string    `gorm:"column:agentfield_server_id;primaryKey"`
	MasterSeedEncrypted []byte    `gorm:"column:master_seed_encrypted;not null"`
	RootDID             string    `gorm:"column:root_did;not null;unique"`
	AgentNodes          string    `gorm:"column:agent_nodes;default:'{}'"`
	TotalDIDs           int       `gorm:"column:total_dids;default:0"`
	CreatedAt           time.Time `gorm:"column:created_at;autoCreateTime"`
	LastKeyRotation     time.Time `gorm:"column:last_key_rotation;autoCreateTime"`
}

func (DIDRegistryModel) TableName() string { return "did_registry" }

type AgentDIDModel struct {
	DID                string    `gorm:"column:did;primaryKey"`
	AgentNodeID        string    `gorm:"column:agent_node_id;not null;index"`
	AgentFieldServerID string    `gorm:"column:agentfield_server_id;not null;index"`
	PublicKeyJWK       string    `gorm:"column:public_key_jwk;not null"`
	DerivationPath     string    `gorm:"column:derivation_path;not null"`
	X25519Epoch        int       `gorm:"column:x25519_epoch;not null;default:0"`
	Reasoners          string    `gorm:"column:reasoners;default:'{}'"`
	Skills             string    `gorm:"column:skills;default:'{}'"`
	Status             string    `gorm:"column:status;not null;default:'active'"`
	RegisteredAt       time.Time `gorm:"column:registered_at;autoCreateTime"`
	CreatedAt          time.Time `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt          time.Time `gorm:"column:updated_at;autoUpdateTime"`
}

func (AgentDIDModel) TableName() string { return "agent_dids" }

type ComponentDIDModel struct {
	DID            string    `gorm:"column:did;primaryKey"`
	AgentDID       string    `gorm:"column:agent_did;not null;index"`
	ComponentType  string    `gorm:"column:component_type;not null;index"`
	FunctionName   string    `gorm:"column:function_name;not null"`
	PublicKeyJWK   string    `gorm:"column:public_key_jwk;not null"`
	DerivationPath string    `gorm:"column:derivation_path;not null"`
	Capabilities   string    `gorm:"column:capabilities;default:'[]'"`
	Tags           string    `gorm:"column:tags;default:'[]'"`
	ExposureLevel  string    `gorm:"column:exposure_level;not null;default:'private'"`
	Status         string    `gorm:"column:status;not null;default:'active';index"`
	CreatedAt      time.Time `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt      time.Time `gorm:"column:updated_at;autoUpdateTime"`
}

func (ComponentDIDModel) TableName() string { return "component_dids" }

type ExecutionVCModel struct {
	VCID              string    `gorm:"column:vc_id;primaryKey"`
	ExecutionID       string    `gorm:"column:execution_id;not null;index;index:idx_execution_vcs_execution_unique,priority:1"`
	WorkflowID        string    `gorm:"column:workflow_id;not null;index"`
	SessionID         string    `gorm:"column:session_id;not null;index"`
	IssuerDID         string    `gorm:"column:issuer_did;not null;index;index:idx_execution_vcs_execution_unique,priority:2"`
	TargetDID         *string   `gorm:"column:target_did;index;index:idx_execution_vcs_execution_unique,priority:3"`
	CallerDID         string    `gorm:"column:caller_did;not null;index"`
	VCDocument        string    `gorm:"column:vc_document;not null"`
	Signature         string    `gorm:"column:signature;not null"`
	StorageURI        string    `gorm:"column:storage_uri;default:''"`
	DocumentSizeBytes int64     `gorm:"column:document_size_bytes;default:0"`
	InputHash         string    `gorm:"column:input_hash;not null"`
	OutputHash        string    `gorm:"column:output_hash;not null"`
	Status            string    `gorm:"column:status;not null;default:'pending';index"`
	ParentVCID        *string   `gorm:"column:parent_vc_id;index"`
	ChildVCIDs        string    `gorm:"column:child_vc_ids;default:'[]'"`
	Kind              string    `gorm:"column:kind;not null;default:'execution';index"`
	TriggerID         *string   `gorm:"column:trigger_id;index"`
	SourceName        *string   `gorm:"column:source_name"`
	EventType         *string   `gorm:"column:event_type"`
	EventID           *string   `gorm:"column:event_id;index"`
	LegacyDuplicate   bool      `gorm:"column:legacy_duplicate;not null;default:false"`
	CreatedAt         time.Time `gorm:"column:created_at;autoCreateTime;index"`
	UpdatedAt         time.Time `gorm:"column:updated_at;autoUpdateTime"`
}

func (ExecutionVCModel) TableName() string { return "execution_vcs" }

type WorkflowVCModel struct {
	WorkflowVCID      string     `gorm:"column:workflow_vc_id;primaryKey"`
	WorkflowID        string     `gorm:"column:workflow_id;not null;index"`
	SessionID         string     `gorm:"column:session_id;not null;index"`
	ComponentVCIDs    string     `gorm:"column:component_vc_ids;default:'[]'"`
	Status            string     `gorm:"column:status;not null;default:'pending';index"`
	StartTime         time.Time  `gorm:"column:start_time;autoCreateTime;index"`
	EndTime           *time.Time `gorm:"column:end_time;index"`
	TotalSteps        int        `gorm:"column:total_steps;default:0"`
	CompletedSteps    int        `gorm:"column:completed_steps;default:0"`
	StorageURI        string     `gorm:"column:storage_uri;default:''"`
	DocumentSizeBytes int64      `gorm:"column:document_size_bytes;default:0"`
	IssuerDID         string     `gorm:"column:issuer_did;default:''"`
	VCDocument        string     `gorm:"column:vc_document;default:''"`
	Signature         string     `gorm:"column:signature;default:''"`
	CreatedAt         time.Time  `gorm:"column:created_at;autoCreateTime;index"`
	UpdatedAt         time.Time  `gorm:"column:updated_at;autoUpdateTime"`
}

func (WorkflowVCModel) TableName() string { return "workflow_vcs" }

type SchemaMigrationModel struct {
	Version     string    `gorm:"column:version;primaryKey"`
	AppliedAt   time.Time `gorm:"column:applied_at;autoCreateTime"`
	Description string    `gorm:"column:description"`
}

func (SchemaMigrationModel) TableName() string { return "schema_migrations" }

type ExecutionWebhookEventModel struct {
	ID           int64     `gorm:"column:id;primaryKey;autoIncrement"`
	ExecutionID  string    `gorm:"column:execution_id;not null;index"`
	EventType    string    `gorm:"column:event_type;not null"`
	Status       string    `gorm:"column:status;not null"`
	HTTPStatus   *int      `gorm:"column:http_status"`
	Payload      *string   `gorm:"column:payload"`
	ResponseBody *string   `gorm:"column:response_body"`
	ErrorMessage *string   `gorm:"column:error_message"`
	CreatedAt    time.Time `gorm:"column:created_at;autoCreateTime"`
}

func (ExecutionWebhookEventModel) TableName() string { return "execution_webhook_events" }

type ExecutionWebhookModel struct {
	ExecutionID   string     `gorm:"column:execution_id;primaryKey"`
	URL           string     `gorm:"column:url;not null"`
	Secret        *string    `gorm:"column:secret"`
	Headers       string     `gorm:"column:headers;default:'{}'"`
	Status        string     `gorm:"column:status;not null;default:'pending'"`
	AttemptCount  int        `gorm:"column:attempt_count;not null;default:0"`
	NextAttemptAt *time.Time `gorm:"column:next_attempt_at"`
	LastAttemptAt *time.Time `gorm:"column:last_attempt_at"`
	LastError     *string    `gorm:"column:last_error"`
	CreatedAt     time.Time  `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt     time.Time  `gorm:"column:updated_at;autoUpdateTime"`
}

func (ExecutionWebhookModel) TableName() string { return "execution_webhooks" }

// ObservabilityWebhookModel represents the global observability webhook configuration.
// This is a singleton table with only one row (id='global').
type ObservabilityWebhookModel struct {
	ID        string    `gorm:"column:id;primaryKey;default:'global'"`
	URL       string    `gorm:"column:url;not null"`
	Secret    *string   `gorm:"column:secret"`
	Headers   string    `gorm:"column:headers;default:'{}'"`
	Enabled   bool      `gorm:"column:enabled;not null;default:true"`
	CreatedAt time.Time `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt time.Time `gorm:"column:updated_at;autoUpdateTime"`
}

func (ObservabilityWebhookModel) TableName() string { return "observability_webhooks" }

// ObservabilityDeadLetterQueueModel represents failed events for retry. The
// Kind discriminator distinguishes the original "observability" forwarder
// queue from "inbound_dispatch" failures emitted by the trigger dispatcher,
// so a single DLQ table serves both pipelines.
type ObservabilityDeadLetterQueueModel struct {
	ID             int64     `gorm:"column:id;primaryKey;autoIncrement"`
	Kind           string    `gorm:"column:kind;not null;default:'observability';index"`
	EventID        string    `gorm:"column:event_id;not null;default:''"`
	EventType      string    `gorm:"column:event_type;not null"`
	EventSource    string    `gorm:"column:event_source;not null"`
	EventTimestamp time.Time `gorm:"column:event_timestamp;not null"`
	Payload        string    `gorm:"column:payload;not null"`
	ErrorMessage   string    `gorm:"column:error_message;not null"`
	RetryCount     int       `gorm:"column:retry_count;not null;default:0"`
	CreatedAt      time.Time `gorm:"column:created_at;autoCreateTime"`
}

func (ObservabilityDeadLetterQueueModel) TableName() string { return "observability_dead_letter_queue" }

// TriggerModel persists a Trigger row. Each row is one binding from a Source
// instance to a target reasoner; code-managed rows are upserted on agent
// registration and cannot be deleted via the UI.
type TriggerModel struct {
	ID             string    `gorm:"column:id;primaryKey"`
	SourceName     string    `gorm:"column:source_name;not null;index"`
	ConfigJSON     string    `gorm:"column:config_json;not null;default:'{}'"`
	SecretEnvVar   string    `gorm:"column:secret_env_var;not null;default:''"`
	TargetNodeID   string    `gorm:"column:target_node_id;not null;index"`
	TargetReasoner string    `gorm:"column:target_reasoner;not null"`
	EventTypes     string    `gorm:"column:event_types;not null;default:'[]'"`
	ManagedBy      string    `gorm:"column:managed_by;not null;default:'ui'"`
	Enabled        bool      `gorm:"column:enabled;not null;default:true"`
	CreatedAt      time.Time `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt      time.Time `gorm:"column:updated_at;autoUpdateTime"`

	// Phase 3 source-of-truth columns. Defaults match migration 031.
	ManualOverrideEnabled bool       `gorm:"column:manual_override_enabled;not null;default:false;index"`
	ManualOverrideAt      *time.Time `gorm:"column:manual_override_at"`
	CodeOrigin            *string    `gorm:"column:code_origin"`
	LastRegisteredAt      *time.Time `gorm:"column:last_registered_at"`
	Orphaned              bool       `gorm:"column:orphaned;not null;default:false;index"`
}

func (TriggerModel) TableName() string { return "triggers" }

// InboundEventModel persists one delivery from a Source. The partial unique
// index idx_inbound_events_idempotency on (source_name, idempotency_key) WHERE
// idempotency_key <> '' is managed outside GORM AutoMigrate via
// ensureInboundEventIdempotencyIndex (and 029_create_triggers.sql) so GORM
// does not create a colliding non-unique index with the same name.
type InboundEventModel struct {
	ID                string     `gorm:"column:id;primaryKey"`
	TriggerID         string     `gorm:"column:trigger_id;not null;index"`
	SourceName        string     `gorm:"column:source_name;not null"`
	EventType         string     `gorm:"column:event_type;not null;default:''"`
	RawPayload        string     `gorm:"column:raw_payload;not null;default:''"`
	NormalizedPayload string     `gorm:"column:normalized_payload;not null;default:''"`
	IdempotencyKey    string     `gorm:"column:idempotency_key;not null;default:''"`
	VCID              string     `gorm:"column:vc_id;not null;default:''"`
	Status            string     `gorm:"column:status;not null;default:'received'"`
	ErrorMessage      string     `gorm:"column:error_message;not null;default:''"`
	ReceivedAt        time.Time  `gorm:"column:received_at;not null;index"`
	ProcessedAt       *time.Time `gorm:"column:processed_at"`
	// DispatchedWorkflowID is the X-Workflow-ID the dispatcher generated for
	// the outbound HTTP request. Recorded so the runs-list and run-dag
	// handlers can correlate a run back to its triggering event without
	// depending on the DID/VC chain being fully wired (which requires
	// the agent SDK to relay X-Parent-VC-ID and emit signed execution VCs).
	DispatchedWorkflowID string `gorm:"column:dispatched_workflow_id;not null;default:'';index"`
	// ReplayOf is the ID of the original inbound_event this row was cloned
	// from. Set by ReplayEvent so UI consumers (and `af verify` audit walks)
	// can show "this event is a replay of X" instead of guessing from
	// payload-equality heuristics. Empty for fresh deliveries.
	ReplayOf string `gorm:"column:replay_of;not null;default:'';index:idx_inbound_events_replay_of"`
}

func (InboundEventModel) TableName() string { return "inbound_events" }

// DIDDocumentModel represents a DID document record for did:web resolution.
type DIDDocumentModel struct {
	DID          string     `gorm:"column:did;primaryKey"`
	AgentID      string     `gorm:"column:agent_id;not null;index"`
	DIDDocument  []byte     `gorm:"column:did_document;type:jsonb;not null"` // JSONB in PostgreSQL, TEXT in SQLite
	PublicKeyJWK string     `gorm:"column:public_key_jwk;not null"`
	RevokedAt    *time.Time `gorm:"column:revoked_at;index"`
	CreatedAt    time.Time  `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt    time.Time  `gorm:"column:updated_at;autoUpdateTime"`
}

func (DIDDocumentModel) TableName() string { return "did_documents" }

// AccessPolicyModel represents a tag-based access policy for cross-agent calls.
type AccessPolicyModel struct {
	ID             int64     `gorm:"column:id;primaryKey;autoIncrement"`
	Name           string    `gorm:"column:name;not null;uniqueIndex"`
	CallerTags     string    `gorm:"column:caller_tags;type:text;not null"` // JSON array
	TargetTags     string    `gorm:"column:target_tags;type:text;not null"` // JSON array
	AllowFunctions string    `gorm:"column:allow_functions;type:text"`      // JSON array
	DenyFunctions  string    `gorm:"column:deny_functions;type:text"`       // JSON array
	Constraints    string    `gorm:"column:constraints;type:text"`          // JSON object
	Action         string    `gorm:"column:action;not null;default:'allow'"`
	Priority       int       `gorm:"column:priority;not null;default:0;index"`
	Enabled        bool      `gorm:"column:enabled;not null;default:true;index"`
	Description    *string   `gorm:"column:description"`
	CreatedAt      time.Time `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt      time.Time `gorm:"column:updated_at;autoUpdateTime"`
}

func (AccessPolicyModel) TableName() string { return "access_policies" }

// AgentTagVCModel stores signed Agent Tag VCs issued on tag approval.
type AgentTagVCModel struct {
	ID         int64      `gorm:"column:id;primaryKey;autoIncrement"`
	AgentID    string     `gorm:"column:agent_id;uniqueIndex;not null"`
	AgentDID   string     `gorm:"column:agent_did;not null;index"`
	VCID       string     `gorm:"column:vc_id;uniqueIndex;not null"`
	VCDocument string     `gorm:"column:vc_document;type:text;not null"`
	Signature  string     `gorm:"column:signature;type:text"`
	IssuedAt   time.Time  `gorm:"column:issued_at;not null"`
	ExpiresAt  *time.Time `gorm:"column:expires_at"`
	RevokedAt  *time.Time `gorm:"column:revoked_at"`
	CreatedAt  time.Time  `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt  time.Time  `gorm:"column:updated_at;autoUpdateTime"`
}

func (AgentTagVCModel) TableName() string { return "agent_tag_vcs" }

// ConfigStorageModel stores configuration files in the database.
// Each record represents a named configuration (e.g. "agentfield.yaml")
// with versioning for audit trail.
type ConfigStorageModel struct {
	ID        int64     `gorm:"column:id;primaryKey;autoIncrement"`
	Key       string    `gorm:"column:key;not null;uniqueIndex"`
	Value     string    `gorm:"column:value;type:text;not null"`
	Version   int       `gorm:"column:version;not null;default:1"`
	CreatedBy *string   `gorm:"column:created_by"`
	UpdatedBy *string   `gorm:"column:updated_by"`
	CreatedAt time.Time `gorm:"column:created_at;autoCreateTime"`
	UpdatedAt time.Time `gorm:"column:updated_at;autoUpdateTime"`
}

func (ConfigStorageModel) TableName() string { return "config_storage" }

// ExecutionUsageModel persists one token/cost usage entry reported by an agent
// SDK in an execution result envelope's "usage" object. Multiple rows may share
// an execution_id (one per LLM/harness entry). Costs are nullable — an entry may
// report tokens without a resolvable cost.
type ExecutionUsageModel struct {
	ID                  int64     `gorm:"column:id;primaryKey;autoIncrement"`
	ExecutionID         string    `gorm:"column:execution_id;not null;index:idx_execution_usage_execution"`
	WorkflowID          string    `gorm:"column:workflow_id;not null;index:idx_execution_usage_workflow"`
	AgentNodeID         string    `gorm:"column:agent_node_id;not null;index:idx_execution_usage_agent_node_id"`
	Reasoner            string    `gorm:"column:reasoner;not null;default:''"`
	Source              string    `gorm:"column:source;not null;default:''"`
	Provider            string    `gorm:"column:provider;not null;default:''"`
	Model               string    `gorm:"column:model;not null;default:'';index:idx_execution_usage_model"`
	Harness             string    `gorm:"column:harness;not null;default:''"`
	InputTokens         int64     `gorm:"column:input_tokens;not null;default:0"`
	OutputTokens        int64     `gorm:"column:output_tokens;not null;default:0"`
	CacheReadTokens     int64     `gorm:"column:cache_read_tokens;not null;default:0"`
	CacheCreationTokens int64     `gorm:"column:cache_creation_tokens;not null;default:0"`
	TotalTokens         int64     `gorm:"column:total_tokens;not null;default:0"`
	CostUSD             *float64  `gorm:"column:cost_usd"`
	CostSource          string    `gorm:"column:cost_source;not null;default:''"`
	CreatedAt           time.Time `gorm:"column:created_at;autoCreateTime;index:idx_execution_usage_created_at"`
}

func (ExecutionUsageModel) TableName() string { return "execution_usage" }

// NodeSuspensionModel persists administrative node suspension state keyed by
// node_id so it applies across all versions of a node and survives restarts,
// heartbeats, status refreshes, and re-registrations.
type NodeSuspensionModel struct {
	NodeID      string    `gorm:"column:node_id;primaryKey"`
	Reason      string    `gorm:"column:reason;not null;default:''"`
	Actor       string    `gorm:"column:actor;not null;default:''"`
	SuspendedAt time.Time `gorm:"column:suspended_at;not null"`
	UpdatedAt   time.Time `gorm:"column:updated_at;autoUpdateTime"`
}

func (NodeSuspensionModel) TableName() string { return "node_suspensions" }

// PendingApprovalCallModel stores durable metadata for calls held while their
// target agent awaits manual tag approval.
type PendingApprovalCallModel struct {
	ID                      int64      `gorm:"column:id;primaryKey;autoIncrement"`
	ExecutionID             string     `gorm:"column:execution_id;not null;uniqueIndex"`
	AgentNodeID             string     `gorm:"column:agent_node_id;not null;index:idx_pending_approval_node_state,priority:1"`
	Kind                    string     `gorm:"column:kind;not null;default:'execute'"`
	State                   string     `gorm:"column:state;not null;default:'held';index:idx_pending_approval_node_state,priority:2;index:idx_pending_approval_state_exp,priority:1"`
	CallerDID               string     `gorm:"column:caller_did;not null;default:''"`
	TargetDID               string     `gorm:"column:target_did;not null;default:''"`
	TargetType              string     `gorm:"column:target_type;not null;default:''"`
	ExecutionMode           string     `gorm:"column:execution_mode;not null;default:'async'"`
	RoutedVersion           string     `gorm:"column:routed_version;not null;default:''"`
	ReplaySourceRunID       string     `gorm:"column:replay_source_run_id;not null;default:''"`
	ReplayBeforeExecutionID string     `gorm:"column:replay_before_execution_id;not null;default:''"`
	ReplayMode              string     `gorm:"column:replay_mode;not null;default:''"`
	InboundEventID          string     `gorm:"column:inbound_event_id;not null;default:''"`
	TriggerID               string     `gorm:"column:trigger_id;not null;default:''"`
	ParentVCID              string     `gorm:"column:parent_vc_id;not null;default:''"`
	RequestID               string     `gorm:"column:request_id;not null;default:''"`
	HeldAt                  time.Time  `gorm:"column:held_at;not null"`
	ExpiresAt               time.Time  `gorm:"column:expires_at;not null;index:idx_pending_approval_state_exp,priority:2"`
	LeaseOwner              *string    `gorm:"column:lease_owner"`
	LeaseExpiresAt          *time.Time `gorm:"column:lease_expires_at"`
	SettledAt               *time.Time `gorm:"column:settled_at"`
	UpdatedAt               time.Time  `gorm:"column:updated_at;autoUpdateTime"`
}

func (PendingApprovalCallModel) TableName() string { return "pending_approval_calls" }
