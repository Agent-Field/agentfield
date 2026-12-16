package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/cli"
	"github.com/Agent-Field/agentfield/control-plane/internal/config"
	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/internal/server"
	"github.com/Agent-Field/agentfield/control-plane/internal/utils"
	"github.com/Agent-Field/agentfield/control-plane/web/client"

	"github.com/spf13/cobra"
	"github.com/spf13/viper"
)

// Build-time version information (set via ldflags during build)
var (
	version = "dev"
	commit  = "none"
	date    = "unknown"
)

func main() {
	// Create version info to pass to CLI
	versionInfo := cli.VersionInfo{
		Version: version,
		Commit:  commit,
		Date:    date,
	}

	rootCmd := cli.NewRootCommand(runServer, versionInfo)
	if err := rootCmd.Execute(); err != nil {
		if cli.IsCLIExitError(err) {
			fmt.Fprintln(os.Stderr, err.Error())
		} else {
			fmt.Fprintln(os.Stderr, cli.AgentHintJSON(err.Error()))
		}
		logger.Logger.Error().Err(err).Msg("Error executing root command")
		os.Exit(cli.ExitCode(err))
	}
}

// loadServerConfig loads the server's configuration and brings the global
// logger in line with it.
//
// Loading and logger configuration are deliberately the same call: the server
// cannot obtain the config it runs on without the configured level having been
// applied, so the level can never be silently left inert again (which is
// exactly what shipped before — cmd/af read logging.level and never used it).
func loadServerConfig(cmd *cobra.Command) (*config.Config, error) {
	cfgFilePath, _ := cmd.Flags().GetString("config")
	cfg, err := loadConfig(cfgFilePath)
	if err != nil {
		return nil, err
	}
	// The CLI root command only knows about --verbose; the AGENTFIELD_LOG_LEVEL
	// env var and logging.level in agentfield.yaml are only visible once the
	// config has been read.
	cli.ApplyConfiguredLogLevel(cmd, cfg.Logging.Level)
	cli.ApplyServerHostFlag(cmd, cfg)
	return cfg, nil
}

// runServer contains the server startup logic for unified CLI
func runServer(cmd *cobra.Command, args []string) {
	logger.Logger.Debug().Msg("AgentField server starting...")

	// Load configuration with better defaults. This also applies the
	// configured log level (see loadServerConfig).
	cfg, err := loadServerConfig(cmd)
	if err != nil {
		logger.Logger.Fatal().Err(err).Msg("Failed to load configuration")
	}
	cfg.Telemetry.AgentFieldVersion = version

	// Override port from flag if provided
	if cmd.Flags().Lookup("port").Changed {
		port, _ := cmd.Flags().GetInt("port")
		cfg.AgentField.Port = port
	}

	// Override from environment variables
	if envPort := os.Getenv("AGENTFIELD_PORT"); envPort != "" {
		if port, err := strconv.Atoi(envPort); err == nil {
			cfg.AgentField.Port = port
		}
	}

	storageModeExplicit := false
	if flag := cmd.Flags().Lookup("storage-mode"); flag != nil && flag.Changed {
		if mode, err := cmd.Flags().GetString("storage-mode"); err == nil && mode != "" {
			cfg.Storage.Mode = mode
			storageModeExplicit = true
		}
	}

	if !storageModeExplicit {
		if envMode := os.Getenv("AGENTFIELD_STORAGE_MODE"); envMode != "" {
			cfg.Storage.Mode = envMode
		}
	}

	var postgresURL string
	if flag := cmd.Flags().Lookup("postgres-url"); flag != nil && flag.Changed {
		postgresURL, _ = cmd.Flags().GetString("postgres-url")
	}
	if postgresURL == "" {
		if env := os.Getenv("AGENTFIELD_POSTGRES_URL"); env != "" {
			postgresURL = env
		} else if env := os.Getenv("AGENTFIELD_STORAGE_POSTGRES_URL"); env != "" {
			postgresURL = env
		}
	}

	if postgresURL != "" {
		cfg.Storage.Postgres.DSN = postgresURL
		cfg.Storage.Postgres.URL = postgresURL
		if !storageModeExplicit {
			cfg.Storage.Mode = "postgres"
		}
	}

	if env := os.Getenv("AGENTFIELD_STORAGE_POSTGRES_HOST"); env != "" {
		cfg.Storage.Postgres.Host = env
	}
	if env := os.Getenv("AGENTFIELD_STORAGE_POSTGRES_PORT"); env != "" {
		if port, err := strconv.Atoi(env); err == nil {
			cfg.Storage.Postgres.Port = port
		}
	}
	if env := os.Getenv("AGENTFIELD_STORAGE_POSTGRES_DATABASE"); env != "" {
		cfg.Storage.Postgres.Database = env
	}
	if env := os.Getenv("AGENTFIELD_STORAGE_POSTGRES_USER"); env != "" {
		cfg.Storage.Postgres.User = env
	}
	if env := os.Getenv("AGENTFIELD_STORAGE_POSTGRES_PASSWORD"); env != "" {
		cfg.Storage.Postgres.Password = env
	}
	if env := os.Getenv("AGENTFIELD_STORAGE_POSTGRES_SSLMODE"); env != "" {
		cfg.Storage.Postgres.SSLMode = env
	}

	if cfg.Storage.Mode == "" {
		cfg.Storage.Mode = "local"
	}

	// Adjust config based on flags
	backendOnly, _ := cmd.Flags().GetBool("backend-only")
	if backendOnly {
		cfg.UI.Enabled = false
	}
	uiDev, _ := cmd.Flags().GetBool("ui-dev")
	if uiDev {
		cfg.UI.Mode = "dev"
		cfg.UI.Enabled = true
	}

	// Disable execution VC generation if flag is set
	if noVC, err := cmd.Flags().GetBool("no-vc-execution"); err == nil && noVC {
		cfg.Features.DID.VCRequirements.RequireVCForExecution = false
		cfg.Features.DID.VCRequirements.PersistExecutionVC = false
		logger.Logger.Warn().Msg("Execution VC generation disabled via --no-vc-execution flag")
	}

	// Build UI if in embedded mode and not in ui-dev mode and UI is not already embedded
	if cfg.UI.Enabled && cfg.UI.Mode == "embedded" && !uiDev && !client.IsUIEmbedded() {
		fmt.Println("Building UI for embedded mode...")
		if err := buildUI(cfg); err != nil {
			log.Printf("Warning: Failed to build UI, UI might not be available: %v", err)
		} else {
			fmt.Println("UI build successful.")
		}
	} else if cfg.UI.Enabled && cfg.UI.Mode == "embedded" && client.IsUIEmbedded() {
		fmt.Println("UI is already embedded in binary, skipping build.")
	}

	// Create AgentField server instance. An incumbent server (the desktop app
	// direct-spawned one, say) makes this fail before any port bind — local
	// storage init hits the incumbent's BoltDB/SQLite file locks. When a
	// healthy AgentField already answers on our port, exit 0 instead of dying,
	// so a launchd-managed second instance stops cleanly rather than
	// relaunch-looping on the lock timeout.
	// Surface build metadata on runtime introspection endpoints.
	server.SetBuildVersion(version, commit, date)
	agentfieldServer, err := server.NewAgentFieldServer(cfg)
	if err != nil {
		if server.ExitCleanIfAlreadyRunning(err, cfg.AgentField.Port) {
			os.Exit(0)
		}
		log.Fatalf("Failed to create AgentField server: %v", err)
	}

	// Start the server in a goroutine so we can open the browser
	go func() {
		fmt.Printf("AgentField server attempting to start on port %d...\n", cfg.AgentField.Port)
		if err := agentfieldServer.Start(); err != nil {
			// Same idempotency rule for a failure at the bind itself (storage
			// somehow shared, port not): a healthy incumbent means exit 0.
			if server.ExitCleanIfAlreadyRunning(err, cfg.AgentField.Port) {
				os.Exit(0)
			}
			log.Fatalf("Failed to start AgentField server: %v", err)
		}
	}()

	// Wait a moment for the server to start before opening browser
	time.Sleep(1 * time.Second)

	openBrowserFlag, _ := cmd.Flags().GetBool("open")
	if cfg.UI.Enabled && openBrowserFlag && !backendOnly {
		uiTargetURL := fmt.Sprintf("http://localhost:%d", cfg.AgentField.Port)
		if cfg.UI.Mode == "dev" {
			// Use configured dev port or environment variable
			devPort := cfg.UI.DevPort
			if envDevPort := os.Getenv("VITE_DEV_PORT"); envDevPort != "" {
				if port, err := strconv.Atoi(envDevPort); err == nil {
					devPort = port
				}
			}
			if devPort == 0 {
				devPort = 5173 // Default Vite port
			}
			uiTargetURL = fmt.Sprintf("http://localhost:%d", devPort)
		}
		fmt.Printf("Opening browser to UI at %s...\n", uiTargetURL)
		openBrowser(uiTargetURL)
	}

	fmt.Printf("AgentField server running on http://localhost:%d\n", cfg.AgentField.Port)
	fmt.Printf("Press Ctrl+C to exit.\n")

	shutdownCtx, stopSignals := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	if err := drainOnShutdown(shutdownCtx, stopSignals, agentfieldServer.BeginDrain, cfg.AgentField.ShutdownMinDelay, agentfieldServer.Stop); err != nil {
		log.Printf("Error during shutdown: %v", err)
		os.Exit(1)
	}
}

// drainOnShutdown blocks until ctx is cancelled by a shutdown signal, restores
// the default signal behavior (so a second signal forces an immediate exit),
// flips the server to draining so readiness probes start failing, waits out
// minDelay while the listener keeps serving, and then runs the server's
// bounded shutdown sequence. minDelay of 0 skips the wait entirely.
func drainOnShutdown(ctx context.Context, stopSignals func(), beginDrain func(), minDelay time.Duration, stop func() error) error {
	waitForShutdown(ctx)
	if stopSignals != nil {
		stopSignals()
	}
	if beginDrain != nil {
		beginDrain()
	}
	fmt.Println("\nShutdown signal received, draining connections...")
	if minDelay > 0 {
		log.Printf("Waiting %s before closing the listener", minDelay)
		time.Sleep(minDelay)
	}
	if err := stop(); err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			log.Printf("Warning: shutdown drain timed out; forced close completed: %v", err)
			return nil
		}
		return err
	}
	fmt.Println("Server stopped gracefully.")
	return nil
}

func waitForShutdown(ctx context.Context) {
	<-ctx.Done()
}

// loadConfig loads configuration with sensible defaults for user experience
func loadConfig(configFile string) (*config.Config, error) {
	// Set environment variable prefixes
	viper.SetEnvPrefix("AGENTFIELD")
	viper.SetEnvKeyReplacer(strings.NewReplacer(".", "_"))
	viper.AutomaticEnv()

	// Explicitly bind environment variables for API auth config
	// This is needed because Viper's AutomaticEnv only works for keys that exist in config
	_ = viper.BindEnv("api.auth.api_key", "AGENTFIELD_API_KEY")
	_ = viper.BindEnv("api.auth.api_key", "AGENTFIELD_API_AUTH_API_KEY")
	_ = viper.BindEnv("observability.webhook.url", "AGENTFIELD_OBSERVABILITY_WEBHOOK_URL")
	_ = viper.BindEnv("observability.webhook.secret", "AGENTFIELD_OBSERVABILITY_WEBHOOK_SECRET")
	_ = viper.BindEnv("observability.webhook.enabled", "AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED")

	// Get the directory where the binary is located for UI paths
	execPath, err := os.Executable()
	if err != nil {
		log.Printf("Warning: Could not determine executable path: %v", err)
		execPath = "."
	}
	execDir := filepath.Dir(execPath)

	if configFile == "" {
		if envConfigFile := os.Getenv("AGENTFIELD_CONFIG_FILE"); envConfigFile != "" {
			configFile = envConfigFile
		}
	}
	if configFile != "" && configFile != "/dev/null" {
		viper.SetConfigFile(configFile)
		if err := viper.ReadInConfig(); err != nil {
			if _, ok := err.(viper.ConfigFileNotFoundError); ok {
				fmt.Println("No config file found, using environment variables and defaults.")
			} else {
				return nil, fmt.Errorf("failed to read config file: %w", err)
			}
		}
	} else if configFile == "" {
		// Look for config in user's home directory first, then relative to exec dir, then local
		homeDir, _ := os.UserHomeDir()
		viper.AddConfigPath(filepath.Join(homeDir, ".agentfield"))
		viper.AddConfigPath(filepath.Join(execDir, "config"))
		viper.AddConfigPath("./config")
		viper.AddConfigPath(".")
		viper.SetConfigName("agentfield")
		viper.SetConfigType("yaml")

		if err := viper.ReadInConfig(); err != nil {
			if _, ok := err.(viper.ConfigFileNotFoundError); ok {
				fmt.Println("No config file found, using environment variables and defaults.")
			} else {
				return nil, fmt.Errorf("failed to read config file: %w", err)
			}
		}
	} else {
		fmt.Println("Skipping config file, using environment variables and defaults.")
	}

	var cfg config.Config
	if err := viper.Unmarshal(&cfg); err != nil {
		return nil, fmt.Errorf("failed to unmarshal config: %w", err)
	}
	config.MarkExecutionCleanupEnabledIfSet(viper.GetViper(), &cfg)

	config.ApplyDefaults(&cfg)
	config.ApplyEnvOverrides(&cfg)
	if err := cfg.Observability.Webhook.Validate(); err != nil {
		return nil, err
	}

	// Apply sensible defaults for user experience
	if cfg.AgentField.Port == 0 {
		cfg.AgentField.Port = 8080
	}
	// Enable UI by default unless explicitly disabled
	if cfg.UI.Mode == "" {
		cfg.UI.Mode = "embedded"
	}
	// Always enable UI by default unless explicitly disabled
	if !viper.IsSet("ui.enabled") {
		cfg.UI.Enabled = true
	}
	if cfg.UI.DevPort == 0 {
		cfg.UI.DevPort = 5173
	}
	if cfg.UI.SourcePath == "" {
		candidateSourcePaths := []string{
			filepath.Join(execDir, "web", "client"),
			filepath.Join(filepath.Dir(execDir), "apps", "platform", "agentfield", "web", "client"),
			filepath.Join("apps", "platform", "agentfield", "web", "client"),
			filepath.Join("web", "client"),
		}
		for _, candidate := range candidateSourcePaths {
			if _, err := os.Stat(candidate); err == nil {
				cfg.UI.SourcePath = candidate
				break
			}
		}
		if cfg.UI.SourcePath == "" {
			cfg.UI.SourcePath = filepath.Join("web", "client")
		}
	}
	if cfg.UI.DistPath == "" {
		candidateDistPaths := []string{
			filepath.Join(cfg.UI.SourcePath, "dist"),
			filepath.Join(execDir, "web", "client", "dist"),
			filepath.Join(filepath.Dir(execDir), "apps", "platform", "agentfield", "web", "client", "dist"),
			filepath.Join("apps", "platform", "agentfield", "web", "client", "dist"),
			filepath.Join("web", "client", "dist"),
		}
		for _, candidate := range candidateDistPaths {
			if _, err := os.Stat(candidate); err == nil {
				cfg.UI.DistPath = candidate
				break
			}
		}
		if cfg.UI.DistPath == "" {
			cfg.UI.DistPath = filepath.Join("web", "client", "dist")
		}
	}

	// Ensure VC generation/persistence defaults remain enabled unless explicitly disabled
	if cfg.Features.DID.Enabled {
		if !viper.IsSet("features.did.vc_requirements.require_vc_registration") {
			cfg.Features.DID.VCRequirements.RequireVCForRegistration = true
		}
		if !viper.IsSet("features.did.vc_requirements.require_vc_execution") {
			cfg.Features.DID.VCRequirements.RequireVCForExecution = true
		}
		if !viper.IsSet("features.did.vc_requirements.require_vc_cross_agent") {
			cfg.Features.DID.VCRequirements.RequireVCForCrossAgent = true
		}
		if !viper.IsSet("features.did.vc_requirements.store_input_output") {
			cfg.Features.DID.VCRequirements.StoreInputOutput = false
		}
		if !viper.IsSet("features.did.vc_requirements.hash_sensitive_data") {
			cfg.Features.DID.VCRequirements.HashSensitiveData = true
		}
		if !viper.IsSet("features.did.vc_requirements.persist_execution_vc") {
			cfg.Features.DID.VCRequirements.PersistExecutionVC = true
		}
		if cfg.Features.DID.VCRequirements.StorageMode == "" {
			cfg.Features.DID.VCRequirements.StorageMode = "inline"
		}
	}

	// Set default storage mode to local if not specified
	if cfg.Storage.Mode == "" {
		cfg.Storage.Mode = "local"
	}
	// Default the local storage paths whenever they are unset — not only when
	// the mode was defaulted. A config file may set mode: "local" while leaving
	// the paths empty (the sample config/agentfield.yaml does exactly that,
	// and it is picked up automatically when af runs next to it), which
	// previously skipped this block and failed startup with "database path is
	// empty". Mirrors cmd/agentfield-server.
	if cfg.Storage.Mode == "local" {
		// Use the universal path management system
		if cfg.Storage.Local.DatabasePath == "" {
			dbPath, err := utils.GetDatabasePath()
			if err != nil {
				return nil, fmt.Errorf("failed to get database path: %w", err)
			}
			cfg.Storage.Local.DatabasePath = dbPath
		}
		if cfg.Storage.Local.KVStorePath == "" {
			kvPath, err := utils.GetKVStorePath()
			if err != nil {
				return nil, fmt.Errorf("failed to get KV store path: %w", err)
			}
			cfg.Storage.Local.KVStorePath = kvPath
		}
		// Ensure all AgentField data directories exist
		if _, err := utils.EnsureDataDirectories(); err != nil {
			return nil, fmt.Errorf("failed to create AgentField data directories: %w", err)
		}
	}

	fmt.Printf("Loaded config - Storage mode: %s, AgentField Port: %d, UI Mode: %s, UI Enabled: %t\n",
		cfg.Storage.Mode, cfg.AgentField.Port, cfg.UI.Mode, cfg.UI.Enabled)

	return &cfg, nil
}

func buildUI(cfg *config.Config) error {
	uiDir := cfg.UI.SourcePath
	if uiDir == "" {
		uiDir = "./web/client"
	}

	// Check if package.json exists
	if _, err := os.Stat(filepath.Join(uiDir, "package.json")); os.IsNotExist(err) {
		log.Printf("UI source path (%s) or package.json not found. Skipping UI build.", uiDir)
		return nil
	}

	fmt.Printf("Building UI in %s...\n", uiDir)

	// Set environment variables for the build process
	buildEnv := os.Environ()

	if cfg.UI.DistPath != "" {
		buildEnv = append(buildEnv, fmt.Sprintf("VITE_BUILD_OUT_DIR=%s", filepath.Base(cfg.UI.DistPath)))
	}

	buildEnv = append(buildEnv, fmt.Sprintf("VITE_API_PROXY_TARGET=http://localhost:%d", cfg.AgentField.Port))

	// Install dependencies
	cmdInstall := exec.Command("npm", "install", "--force")
	cmdInstall.Dir = uiDir
	cmdInstall.Env = buildEnv
	cmdInstall.Stdout = os.Stdout
	cmdInstall.Stderr = os.Stderr
	if err := cmdInstall.Run(); err != nil {
		return fmt.Errorf("failed to install UI dependencies: %w", err)
	}

	// Build for production
	cmdBuild := exec.Command("npm", "run", "build")
	cmdBuild.Dir = uiDir
	cmdBuild.Env = buildEnv
	cmdBuild.Stdout = os.Stdout
	cmdBuild.Stderr = os.Stderr
	if err := cmdBuild.Run(); err != nil {
		return fmt.Errorf("failed to build UI: %w", err)
	}
	return nil
}

func openBrowser(url string) {
	var err error
	switch runtime.GOOS {
	case "linux":
		err = exec.Command("xdg-open", url).Start()
	case "windows":
		err = exec.Command("rundll32", "url.dll,FileProtocolHandler", url).Start()
	case "darwin":
		err = exec.Command("open", url).Start()
	default:
		err = fmt.Errorf("unsupported platform")
	}
	if err != nil {
		log.Printf("Failed to open browser: %v. Please open manually: %s", err, url)
	}
}
