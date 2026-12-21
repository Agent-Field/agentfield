import type { HarnessProvider } from './base.js';
import { resolveRoot } from './base.js';
import type { RawResult } from '../types.js';
import { createMetrics, createRawResult } from '../types.js';
import { resolveModelAndVariant } from '../modelVariant.js';
import { HarnessProviderUnavailable } from '../availability.js';

type QueryInput = {
  prompt: string;
  options: Record<string, unknown>;
};

type ClaudeSdkModule = {
  query: (input: QueryInput) => AsyncIterable<unknown>;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function getString(record: Record<string, unknown>, key: string): string | undefined {
  const value = record[key];
  return typeof value === 'string' ? value : undefined;
}

function getNumber(record: Record<string, unknown>, key: string): number | undefined {
  const value = record[key];
  return typeof value === 'number' ? value : undefined;
}

export class ClaudeCodeProvider implements HarnessProvider {
  public async execute(prompt: string, options: Record<string, unknown>): Promise<RawResult> {
    let sdk: ClaudeSdkModule;
    try {
      const mod = await import('@anthropic-ai/claude-agent-sdk');
      sdk = mod as ClaudeSdkModule;
    } catch {
      throw new HarnessProviderUnavailable('claude-code', {
        binary: '@anthropic-ai/claude-agent-sdk',
        installCommand: 'npm install @anthropic-ai/claude-agent-sdk',
      });
    }

    const agentOptions: Record<string, unknown> = {};
    // claude-agent-sdk has no reasoning-effort knob; strip any "#variant"
    // suffix so the SDK receives a valid model id, and drop the variant.
    const { model: modelValue } = resolveModelAndVariant(options);
    if (modelValue !== undefined) agentOptions.model = modelValue;
    const root = resolveRoot(options);
    if (root !== undefined) agentOptions.cwd = root;
    if (options.maxTurns !== undefined) agentOptions.maxTurns = options.maxTurns;
    if (options.tools !== undefined) agentOptions.allowedTools = options.tools;
    if (options.systemPrompt !== undefined) agentOptions.systemPrompt = options.systemPrompt;
    if (options.maxBudgetUsd !== undefined) agentOptions.maxBudgetUsd = options.maxBudgetUsd;
    if (options.permissionMode !== undefined) {
      const modeMap: Record<string, string> = { auto: 'bypassPermissions', plan: 'plan' };
      const raw = String(options.permissionMode);
      agentOptions.permissionMode = modeMap[raw] ?? raw;
    }
    if (options.env !== undefined) agentOptions.env = options.env;

    const messages: Array<Record<string, unknown>> = [];
    let resultText: string | undefined;
    let isError = false;
    let errorMessage: string | undefined;
    let totalCost: number | undefined;
    let numTurns = 0;
    let sessionId = '';
    let usageObj: Record<string, unknown> | undefined;
    let inputTokens: number | undefined;
    let outputTokens: number | undefined;
    let cacheReadTokens: number | undefined;
    let cacheCreationTokens: number | undefined;
    let modelName: string | undefined;
    const startApi = Date.now();

    try {
      for await (const msg of sdk.query({ prompt, options: agentOptions })) {
        const msgObj = isRecord(msg) ? msg : { raw: String(msg) };
        messages.push(msgObj);

        const msgType = getString(msgObj, 'type') ?? '';
        if (msgType === 'result') {
          // The last result message wins, so reset the error state on each one.
          const subtype = getString(msgObj, 'subtype');
          isError = msgObj.is_error === true || subtype?.startsWith('error') === true;
          errorMessage = undefined;
          if (isError) {
            const errors = Array.isArray(msgObj.errors)
              ? msgObj.errors.filter((error): error is string => typeof error === 'string')
              : [];
            // A `success` subtype with is_error carries the API error text in
            // `result`; the error_* subtypes carry it in `errors`.
            const resultDetail = typeof msgObj.result === 'string' ? msgObj.result.trim() : '';
            const subtypeDetail = subtype !== undefined && subtype !== 'success' ? subtype : '';
            const apiStatus = getNumber(msgObj, 'api_error_status');
            const apiStatusDetail = apiStatus !== undefined ? `API error (HTTP ${apiStatus})` : '';
            errorMessage =
              errors.join('\n') || resultDetail || apiStatusDetail || subtypeDetail || 'Claude Code execution failed';
          }

          const resultValue = msgObj.result ?? msgObj.text;
          resultText = typeof resultValue === 'string' ? resultValue : resultValue == null ? '' : String(resultValue);

          const sid = getString(msgObj, 'session_id');
          if (sid !== undefined) {
            sessionId = sid;
          }

          const costUsd = getNumber(msgObj, 'cost_usd');
          const totalCostUsd = getNumber(msgObj, 'total_cost_usd');
          if (costUsd !== undefined) {
            totalCost = costUsd;
          } else if (totalCostUsd !== undefined) {
            totalCost = totalCostUsd;
          }

          const turns = getNumber(msgObj, 'num_turns');
          numTurns = turns === undefined ? messages.length : Math.trunc(turns);

          // The result message carries token usage alongside cost:
          // {input_tokens, output_tokens, cache_read_input_tokens,
          //  cache_creation_input_tokens}. Best effort — absent fields stay
          // undefined so downstream recording can tell "unknown" from zero.
          if (isRecord(msgObj.usage)) {
            usageObj = msgObj.usage;
            inputTokens = getNumber(usageObj, 'input_tokens');
            outputTokens = getNumber(usageObj, 'output_tokens');
            cacheReadTokens = getNumber(usageObj, 'cache_read_input_tokens');
            cacheCreationTokens = getNumber(usageObj, 'cache_creation_input_tokens');
          }
          modelName = getString(msgObj, 'model') ?? modelName;
        } else if (msgType === 'assistant') {
          // Assistant messages carry the underlying API message, whose
          // `model` identifies what actually ran.
          if (modelName === undefined && isRecord(msgObj.message)) {
            modelName = getString(msgObj.message, 'model');
          }
          if (resultText !== undefined) continue;
          let content: unknown = msgObj.content;
          if (content === undefined && isRecord(msgObj.message)) {
            content = msgObj.message.content;
          }

          if (typeof content === 'string') {
            resultText = content;
          } else if (Array.isArray(content)) {
            for (const block of content) {
              if (isRecord(block) && block.type === 'text' && typeof block.text === 'string') {
                resultText = block.text;
              }
            }
          }
        }
      }

      return createRawResult({
        result: resultText,
        messages,
        metrics: createMetrics({
          durationApiMs: Date.now() - startApi,
          numTurns,
          totalCostUsd: totalCost,
          sessionId,
          usage: usageObj,
          inputTokens,
          outputTokens,
          cacheReadTokens,
          cacheCreationTokens,
          model: modelName,
        }),
        isError,
        errorMessage,
      });
    } catch (error: unknown) {
      return createRawResult({
        result: undefined,
        messages,
        metrics: createMetrics({ durationApiMs: Date.now() - startApi, sessionId }),
        isError: true,
        errorMessage: error instanceof Error ? error.message : String(error),
      });
    }
  }
}
