import { spawn } from 'node:child_process';
import { constants } from 'node:os';
import { applyOpenRouterAttributionEnv } from '../ai/openrouterAttribution.js';
import { ensureCliAvailable } from './availability.js';

export interface CliResult {
  stdout: string;
  stderr: string;
  exitCode: number;
}

const DEFAULT_IDLE_SECONDS = 120;
const providerCommands = new WeakMap<string[], string>();

/** Attach provider identity without changing the command passed to `spawn`. */
export function markProviderCommand<T extends string[]>(provider: string, command: T): T {
  providerCommands.set(command, provider);
  return command;
}

/**
 * Resolve the no-progress watchdog window in milliseconds.
 *
 * Precedence: explicit `idleSeconds`, then env
 * `AGENTFIELD_HARNESS_IDLE_SECONDS`, then `DEFAULT_IDLE_SECONDS` (120s).
 * A value <= 0 disables the watchdog and returns `undefined`.
 */
function resolveIdleMs(idleSeconds?: number): number | undefined {
  let seconds = idleSeconds;
  if (seconds === undefined) {
    const raw = process.env.AGENTFIELD_HARNESS_IDLE_SECONDS;
    const parsed = raw !== undefined ? Number(raw) : NaN;
    seconds = Number.isFinite(parsed) ? parsed : DEFAULT_IDLE_SECONDS;
  }
  return seconds > 0 ? seconds * 1000 : undefined;
}

export async function runCli(
  cmd: string[],
  options?: {
    env?: NodeJS.ProcessEnv;
    cwd?: string;
    timeout?: number;
    idleSeconds?: number;
    inputText?: string;
  }
): Promise<CliResult> {
  const [bin, ...args] = cmd;
  const parsedParentDepth = Number.parseInt(process.env.AGENTFIELD_HARNESS_DEPTH ?? '', 10);
  const parentDepth = Number.isFinite(parsedParentDepth) && parsedParentDepth >= 0
    ? parsedParentDepth
    : 0;
  const env = {
    ...process.env,
    AGENTFIELD_HARNESS_DEPTH: String(parentDepth + 1),
    ...options?.env
  };
  applyOpenRouterAttributionEnv(env);
  const provider = providerCommands.get(cmd);
  if (provider) {
    ensureCliAvailable(provider, bin, undefined, env);
  }

  return new Promise((resolve, reject) => {
    const hasInput = options?.inputText !== undefined;
    // 'ignore' on stdin gives the child an immediate EOF instead of an open
    // pipe that never closes (a hang risk if the child probes stdin). Providers
    // with large or sensitive prompts can explicitly pipe text over stdin.
    const proc = spawn(bin, args, {
      env,
      cwd: options?.cwd,
      stdio: [hasInput ? 'pipe' : 'ignore', 'pipe', 'pipe'],
    });

    if (hasInput) {
      // A child that exits before reading its prompt (a startup error, a bad
      // key) closes the pipe; that EPIPE must not become an uncaught exception
      // in the agent process. The exit code and stderr still report the failure.
      proc.stdin?.on('error', () => undefined);
      proc.stdin?.end(options.inputText);
    }

    let stdout = '';
    let stderr = '';
    let settled = false;
    let lastActivity = Date.now();

    // Both stdout and stderr are drained concurrently via their own 'data'
    // listeners, so a full stderr pipe cannot deadlock the read of stdout.
    proc.stdout!.on('data', (data: Uint8Array | string) => {
      stdout += data.toString();
      lastActivity = Date.now();
    });
    proc.stderr!.on('data', (data: Uint8Array | string) => {
      stderr += data.toString();
      lastActivity = Date.now();
    });

    // Wall-clock cap: outer bound, unchanged behavior.
    const timer = options?.timeout
      ? setTimeout(() => {
          if (settled) {
            return;
          }
          settled = true;
          cleanup();
          proc.kill('SIGKILL');
          reject(new Error(`CLI timed out after ${options.timeout}ms`));
        }, options.timeout)
      : undefined;

    // No-progress (idle) watchdog: if no chunk arrives for idleMs, kill the
    // child and reject, rather than waiting for the full wall-clock cap.
    const idleMs = resolveIdleMs(options?.idleSeconds);
    const idleTimer = idleMs
      ? setInterval(() => {
          if (settled) {
            return;
          }
          if (Date.now() - lastActivity >= idleMs) {
            settled = true;
            cleanup();
            proc.kill('SIGKILL');
            reject(
              new Error(
                `CLI made no progress for ${Math.round(idleMs / 1000)}s`
              )
            );
          }
        }, Math.min(idleMs, 1000))
      : undefined;

    function cleanup(): void {
      if (timer) {
        clearTimeout(timer);
      }
      if (idleTimer) {
        clearInterval(idleTimer);
      }
    }

    proc.on('close', (code, signal) => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      const signalNumber = signal ? constants.signals[signal] : undefined;
      resolve({
        stdout,
        stderr,
        exitCode: code ?? (signalNumber === undefined ? 0 : -signalNumber),
      });
    });

    proc.on('error', (err) => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      reject(err);
    });
  });
}

export function parseJsonl(text: string): Array<Record<string, unknown>> {
  const events: Array<Record<string, unknown>> = [];
  for (const line of text.split('\n')) {
    const trimmed = line.trim();
    if (!trimmed) {
      continue;
    }
    try {
      events.push(JSON.parse(trimmed) as Record<string, unknown>);
    } catch {
      continue;
    }
  }
  return events;
}

export function extractFinalText(events: Array<Record<string, unknown>>): string | undefined {
  let result: string | undefined;
  for (const event of events) {
    const type = event.type;
    if (type === 'item.completed') {
      const item = event.item;
      if (typeof item === 'object' && item !== null) {
        const itemType = (item as Record<string, unknown>).type;
        const itemText = (item as Record<string, unknown>).text;
        if (itemType === 'agent_message' && typeof itemText === 'string') {
          result = itemText;
        }
      }
    } else if (type === 'result') {
      const candidate = event.result ?? event.text;
      if (typeof candidate === 'string') {
        result = candidate;
      }
    } else if (type === 'turn.completed' && typeof event.text === 'string') {
      result = event.text;
    } else if ((type === 'message' || type === 'assistant') && typeof event.content === 'string') {
      result = event.content;
    }
  }
  return result;
}

export interface TokenUsage {
  inputTokens?: number;
  outputTokens?: number;
  cacheReadTokens?: number;
  cacheCreationTokens?: number;
  totalTokens?: number;
  usage?: Record<string, unknown>;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseIntField(obj: Record<string, unknown>, ...names: string[]): number | undefined {
  for (const name of names) {
    const val = obj[name];
    if (val === undefined || val === null) {
      continue;
    }
    if (typeof val === 'number' && Number.isFinite(val)) {
      return Math.trunc(val);
    }
    return undefined;
  }
  return undefined;
}

/**
 * Best-effort token counts from JSONL events, when the CLI reports them.
 *
 * Scans events for a `usage` object (top-level or nested under `item`/`turn`)
 * and normalizes OpenAI/Codex (`input_tokens`, `output_tokens`,
 * `cached_input_tokens`) and Anthropic-native (`cache_read_input_tokens`,
 * `cache_creation_input_tokens`) shapes. The last usage object seen wins.
 */
export function extractTokenUsage(events: Array<Record<string, unknown>>): TokenUsage {
  let lastUsage: Record<string, unknown> | undefined;
  for (const event of events) {
    if (isRecord(event.usage)) {
      lastUsage = event.usage;
      continue;
    }
    const nested = isRecord(event.item) ? event.item : isRecord(event.turn) ? event.turn : undefined;
    if (nested && isRecord(nested.usage)) {
      lastUsage = nested.usage;
    }
  }

  if (!lastUsage) {
    return {};
  }

  const inputTokens = parseIntField(lastUsage, 'input_tokens', 'prompt_tokens');
  const outputTokens = parseIntField(lastUsage, 'output_tokens', 'completion_tokens');
  const cacheReadTokens = parseIntField(lastUsage, 'cache_read_input_tokens', 'cached_input_tokens');
  const cacheCreationTokens = parseIntField(lastUsage, 'cache_creation_input_tokens');
  const explicitTotal = parseIntField(lastUsage, 'total_tokens');
  const totalTokens =
    explicitTotal ??
    (inputTokens !== undefined || outputTokens !== undefined
      ? (inputTokens ?? 0) + (outputTokens ?? 0)
      : undefined);

  return {
    inputTokens,
    outputTokens,
    cacheReadTokens,
    cacheCreationTokens,
    totalTokens,
    usage: lastUsage,
  };
}
