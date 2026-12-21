import type { HarnessProvider } from './base.js';
import { argvSafe, resolveRoot, taskInput } from './base.js';
import type { RawResult } from '../types.js';
import { createRawResult, createMetrics } from '../types.js';
import { markProviderCommand, runCli, parseJsonl, extractFinalText, extractTokenUsage } from '../cli.js';
import { HarnessProviderUnavailable, providerUnavailable } from '../availability.js';
import { resolveModelAndVariant } from '../modelVariant.js';

export class CodexProvider implements HarnessProvider {
  private readonly bin: string;

  constructor(binPath = 'codex') {
    this.bin = binPath;
  }

  async execute(prompt: string, options: Record<string, unknown>): Promise<RawResult> {
    // codex gets no system-prompt flag here, so prepend it to the task.
    const input = taskInput(prompt, options.systemPrompt ?? options.system_prompt);
    const cmd = [this.bin, 'exec', '--json'];
    const root = resolveRoot(options);

    if (root) {
      cmd.push('-C', root);
    }
    if (options.permissionMode === 'auto') {
      cmd.push('--full-auto');
    }

    // Model via -m; reasoning effort has no dedicated flag — it's the
    // model_reasoning_effort config key. The effort comes from a "#variant"
    // suffix on the model (or an explicit options.variant), e.g.
    // "gpt-5.3-codex#high".
    const { model: modelValue, variant: variantValue } = resolveModelAndVariant(options);
    if (modelValue) {
      cmd.push('-m', modelValue);
    }
    if (variantValue) {
      cmd.push('-c', `model_reasoning_effort=${variantValue}`);
    }

    cmd.push(argvSafe(input));

    const startApi = Date.now();
    try {
      const { stdout, stderr, exitCode } = await runCli(markProviderCommand('codex', cmd), {
        env: options.env as Record<string, string> | undefined,
        cwd: root,
      });

      const events = parseJsonl(stdout);
      const resultText = extractFinalText(events);

      let numTurns = 0;
      let sessionId = '';
      for (const event of events) {
        if (event.type === 'turn.completed') {
          numTurns += 1;
        }
        if (event.type === 'thread.started') {
          const threadId = event.thread_id;
          if (typeof threadId === 'string') {
            sessionId = threadId;
          }
        }
      }

      // A negative exit code means the CLI died from a signal, so any text is partial.
      const killed = exitCode < 0;
      const isError = killed || (exitCode !== 0 && !resultText);
      let errorMessage = isError ? stderr.trim() : undefined;
      if (killed) {
        errorMessage = `Process killed by signal ${-exitCode}.`;
        if (stderr.trim()) {
          errorMessage += ` stderr: ${stderr.trim().slice(0, 500)}`;
        }
      }

      const tokenUsage = extractTokenUsage(events);

      return createRawResult({
        result: resultText,
        messages: events,
        metrics: createMetrics({
          durationApiMs: Date.now() - startApi,
          numTurns,
          sessionId,
          model: modelValue,
          ...tokenUsage,
        }),
        isError,
        errorMessage,
        failureType: isError ? 'crash' : 'none',
        returnCode: exitCode,
      });
    } catch (err) {
      if (err instanceof HarnessProviderUnavailable) {
        throw err;
      }
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes('ENOENT')) {
        throw providerUnavailable('codex', this.bin);
      }
      return createRawResult({
        isError: true,
        errorMessage: msg,
        metrics: createMetrics({ durationApiMs: Date.now() - startApi }),
      });
    }
  }
}
