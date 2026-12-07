import type { HarnessProvider } from './base.js';
import { argvSafe, resolveRoot, taskInput } from './base.js';
import type { RawResult } from '../types.js';
import { createRawResult, createMetrics } from '../types.js';
import { markProviderCommand, runCli } from '../cli.js';
import { HarnessProviderUnavailable, providerUnavailable } from '../availability.js';
import { resolveModelAndVariant } from '../modelVariant.js';

export class GeminiProvider implements HarnessProvider {
  private readonly bin: string;

  constructor(binPath = 'gemini') {
    this.bin = binPath;
  }

  async execute(prompt: string, options: Record<string, unknown>): Promise<RawResult> {
    // gemini gets no system-prompt flag here, so prepend it to the task.
    const input = taskInput(prompt, options.systemPrompt ?? options.system_prompt);
    const cmd = [this.bin];

    if (options.permissionMode === 'auto') {
      cmd.push('--yolo');
    } else if (options.permissionMode === 'plan') {
      cmd.push('--approval-mode', 'plan');
    }
    // gemini has no reasoning-effort flag; strip any "#variant" suffix so
    // the CLI still receives a valid model id.
    const { model: modelValue } = resolveModelAndVariant(options);
    if (modelValue) {
      cmd.push('-m', modelValue);
    }
    cmd.push('-p', argvSafe(input));

    const startApi = Date.now();
    try {
      const { stdout, stderr, exitCode } = await runCli(markProviderCommand('gemini', cmd), {
        env: options.env as Record<string, string> | undefined,
        cwd: resolveRoot(options),
      });

      const resultText = stdout.trim() || undefined;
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

      return createRawResult({
        result: resultText,
        messages: [],
        metrics: createMetrics({
          durationApiMs: Date.now() - startApi,
          numTurns: resultText ? 1 : 0,
          sessionId: '',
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
        throw providerUnavailable('gemini', this.bin);
      }
      return createRawResult({
        isError: true,
        errorMessage: msg,
        metrics: createMetrics({ durationApiMs: Date.now() - startApi }),
      });
    }
  }
}
