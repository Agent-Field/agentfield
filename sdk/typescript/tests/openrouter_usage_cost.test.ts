import { afterEach, describe, expect, it, vi } from 'vitest';
import type express from 'express';
import { jsonSchema, tool } from 'ai';
import { z } from 'zod';
import { AIClient } from '../src/ai/AIClient.js';
import { executeToolCallLoop } from '../src/ai/ToolCalling.js';
import type { Agent } from '../src/agent/Agent.js';
import { ExecutionContext } from '../src/context/ExecutionContext.js';

function makeContext(executionId: string) {
  return new ExecutionContext({
    input: {},
    metadata: { executionId, reasonerId: 'openrouter-test' },
    req: {} as express.Request,
    res: {} as express.Response,
    agent: { getExecutionLogger: vi.fn() } as unknown as Agent
  });
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' }
  });
}

function sseResponse(events: Array<unknown>): Response {
  const encoder = new TextEncoder();
  const payload =
    events.map((event) => `data: ${typeof event === 'string' ? event : JSON.stringify(event)}\n\n`).join('');
  return new Response(
    new ReadableStream({
      start(controller) {
        controller.enqueue(encoder.encode(payload));
        controller.close();
      }
    }),
    {
      status: 200,
      headers: { 'Content-Type': 'text/event-stream' }
    }
  );
}

function makeChatCompletion(options: {
  content?: string | null;
  toolCalls?: Array<{ id: string; name: string; args: Record<string, unknown> }>;
  promptTokens: number;
  completionTokens: number;
  cost: number;
}) {
  const finishReason = options.toolCalls?.length ? 'tool_calls' : 'stop';
  return {
    id: 'chatcmpl-test',
    object: 'chat.completion',
    created: 1700000000,
    model: 'qwen/qwen3-coder',
    choices: [
      {
        index: 0,
        message: {
          role: 'assistant',
          content: options.content ?? null,
          ...(options.toolCalls?.length
            ? {
                tool_calls: options.toolCalls.map((tc) => ({
                  id: tc.id,
                  type: 'function',
                  function: { name: tc.name, arguments: JSON.stringify(tc.args) }
                }))
              }
            : {})
        },
        finish_reason: finishReason
      }
    ],
    usage: {
      prompt_tokens: options.promptTokens,
      completion_tokens: options.completionTokens,
      total_tokens: options.promptTokens + options.completionTokens,
      cost: options.cost
    }
  };
}

function makeStreamChunk(options: {
  delta?: string;
  finishReason?: string | null;
  usage?: { prompt_tokens: number; completion_tokens: number; total_tokens: number; cost?: number } | null;
}) {
  return {
    id: 'chatcmpl-stream-test',
    object: 'chat.completion.chunk',
    created: 1700000000,
    model: 'qwen/qwen3-coder',
    choices: [
      {
        index: 0,
        delta: options.delta !== undefined ? { content: options.delta } : {},
        finish_reason: options.finishReason ?? null
      }
    ],
    ...(options.usage !== undefined ? { usage: options.usage } : {})
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('OpenRouter usage.cost fallback with real AI SDK + @ai-sdk/openai (#1248)', () => {
  it('captures usage.cost on client.generate text calls', async () => {
    const requestBodies: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_input: unknown, init?: RequestInit) => {
        if (typeof init?.body === 'string') requestBodies.push(JSON.parse(init.body));
        return jsonResponse(
          makeChatCompletion({ content: 'hello back', promptTokens: 10, completionTokens: 5, cost: 0.01 })
        );
      })
    );

    const client = new AIClient({ provider: 'openrouter', apiKey: 'or-test', model: 'qwen/qwen3-coder' });
    const ctx = makeContext('exec-or-text');

    const text = await ExecutionContext.run(ctx, () => client.generate('hello'));
    expect(text).toBe('hello back');
    expect(requestBodies[0]?.usage).toEqual({ include: true });

    const wire = ctx.costTracker.serialize();
    expect(wire.total_cost_usd).toBe(0.01);
    expect(wire.entries).toEqual([
      expect.objectContaining({
        provider: 'openrouter',
        routing_provider: 'openrouter',
        input_tokens: 10,
        output_tokens: 5,
        total_tokens: 15,
        cost_usd: 0.01,
        cost_source: 'provider'
      })
    ]);
  });

  it('captures usage.cost on client.generate structured schema calls (generateObject)', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_input: unknown, init?: RequestInit) => {
        const parsed = typeof init?.body === 'string' ? JSON.parse(init.body) : {};
        const usesToolCall = Array.isArray(parsed.tools) && parsed.tools.length > 0;
        const toolName = usesToolCall ? parsed.tools[0]?.function?.name ?? 'json' : undefined;
        return jsonResponse(
          makeChatCompletion({
            content: usesToolCall ? null : JSON.stringify({ ok: true }),
            toolCalls: usesToolCall ? [{ id: 'call_1', name: toolName, args: { ok: true } }] : undefined,
            promptTokens: 12,
            completionTokens: 4,
            cost: 0.01
          })
        );
      })
    );

    const client = new AIClient({ provider: 'openrouter', apiKey: 'or-test', model: 'qwen/qwen3-coder' });
    const ctx = makeContext('exec-or-schema');

    const out = await ExecutionContext.run(ctx, () =>
      client.generate('hello', { schema: z.object({ ok: z.boolean() }) })
    );
    expect(out).toEqual({ ok: true });

    const wire = ctx.costTracker.serialize();
    expect(wire.total_cost_usd).toBe(0.01);
    expect(wire.entries[0]).toMatchObject({
      cost_usd: 0.01,
      cost_source: 'provider',
      input_tokens: 12,
      output_tokens: 4,
      total_tokens: 16
    });
  });

  it('captures the final raw usage.cost chunk on client.stream calls', async () => {
    const requestBodies: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_input: unknown, init?: RequestInit) => {
        if (typeof init?.body === 'string') requestBodies.push(JSON.parse(init.body));
        return sseResponse([
          makeStreamChunk({ delta: 'hel' }),
          makeStreamChunk({
            delta: 'lo',
            usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12, cost: 0.004 }
          }),
          makeStreamChunk({
            finishReason: 'stop',
            usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15, cost: 0.01 }
          }),
          makeStreamChunk({ usage: null }),
          '[DONE]'
        ]);
      })
    );

    const client = new AIClient({ provider: 'openrouter', apiKey: 'or-test', model: 'qwen/qwen3-coder' });
    const ctx = makeContext('exec-or-stream');

    let text = '';
    await ExecutionContext.run(ctx, async () => {
      const stream = await client.stream('hello');
      for await (const chunk of stream) text += chunk;
    });

    expect(text).toBe('hello');
    expect(requestBodies[0]?.usage).toEqual({ include: true });

    const wire = ctx.costTracker.serialize();
    expect(wire.total_cost_usd).toBe(0.01);
    expect(wire.entries).toEqual([
      expect.objectContaining({
        provider: 'openrouter',
        routing_provider: 'openrouter',
        input_tokens: 10,
        output_tokens: 5,
        total_tokens: 15,
        cost_usd: 0.01,
        cost_source: 'provider'
      })
    ]);
  });

  it('sums per-step response.body.usage.cost across multi-step executeToolCallLoop calls', async () => {
    let callCount = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        callCount++;
        if (callCount === 1) {
          return jsonResponse(
            makeChatCompletion({
              toolCalls: [{ id: 'tc-1', name: 'noop', args: {} }],
              promptTokens: 10,
              completionTokens: 4,
              cost: 0.01
            })
          );
        }
        return jsonResponse(
          makeChatCompletion({
            content: 'all done',
            promptTokens: 20,
            completionTokens: 6,
            cost: 0.02
          })
        );
      })
    );

    const client = new AIClient({ provider: 'openrouter', apiKey: 'or-test', model: 'qwen/qwen3-coder' });
    const ctx = makeContext('exec-or-tools');
    const callSpy = vi.fn(async () => ({ ok: true }));

    const res = await ExecutionContext.run(ctx, () =>
      executeToolCallLoop(
        { discover: vi.fn(), call: callSpy } as any,
        'run tool',
        {
          noop: tool({
            description: 'noop',
            inputSchema: jsonSchema({ type: 'object', properties: {} })
          })
        } as any,
        { maxTurns: 3, maxToolCalls: 2 },
        false,
        () => client.getModel(),
        {},
        client.resolveModelChoice()
      )
    );

    expect(res.text).toBe('all done');
    expect(callSpy).toHaveBeenCalledTimes(1);

    const wire = ctx.costTracker.serialize();
    expect(wire.entries).toHaveLength(1);
    expect(wire.entries[0]).toMatchObject({
      provider: 'openrouter',
      cost_source: 'provider',
      input_tokens: 30,
      output_tokens: 10,
      total_tokens: 40
    });
    expect(wire.entries[0].cost_usd).toBeCloseTo(0.03, 10);
    expect(wire.total_cost_usd).toBeCloseTo(0.03, 10);
  });

  it('preserves measured zero cost (0) for both generate and stream', async () => {
    let call = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        call++;
        if (call === 1) {
          return jsonResponse(
            makeChatCompletion({ content: 'free-gen', promptTokens: 5, completionTokens: 2, cost: 0 })
          );
        }
        return sseResponse([
          makeStreamChunk({ delta: 'free-stream' }),
          makeStreamChunk({
            finishReason: 'stop',
            usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8, cost: 0 }
          }),
          '[DONE]'
        ]);
      })
    );

    const client = new AIClient({ provider: 'openrouter', apiKey: 'or-test', model: 'qwen/qwen3-coder' });
    const ctx = makeContext('exec-or-zero');

    await ExecutionContext.run(ctx, async () => {
      await client.generate('free');
      const stream = await client.stream('free');
      for await (const _chunk of stream) {
        /* consume */
      }
    });

    const wire = ctx.costTracker.serialize();
    expect(wire.total_cost_usd).toBe(0);
    expect(wire.entries).toHaveLength(2);
    for (const entry of wire.entries) {
      expect(entry.cost_usd).toBe(0);
      expect(entry.cost_source).toBe('provider');
    }
  });

  it('isolates raw chunk cost across stream retry attempts', async () => {
    let attempt = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        attempt++;
        if (attempt === 1) {
          return sseResponse([
            makeStreamChunk({
              usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2, cost: 0.99 }
            }),
            { error: { message: '429 Too Many Requests', type: 'rate_limit_error', code: '429' } },
            '[DONE]'
          ]);
        }
        if (attempt === 2) {
          return sseResponse([
            makeStreamChunk({ delta: 'ok-1' }),
            makeStreamChunk({
              finishReason: 'stop',
              usage: { prompt_tokens: 4, completion_tokens: 2, total_tokens: 6, cost: 0.01 }
            }),
            '[DONE]'
          ]);
        }
        if (attempt === 3) {
          return sseResponse([
            makeStreamChunk({
              usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2, cost: 0.99 }
            }),
            { error: { message: '429 Too Many Requests', type: 'rate_limit_error', code: '429' } },
            '[DONE]'
          ]);
        }
        return sseResponse([
          makeStreamChunk({ delta: 'ok-2' }),
          makeStreamChunk({
            finishReason: 'stop',
            usage: { prompt_tokens: 4, completion_tokens: 2, total_tokens: 6 }
          }),
          '[DONE]'
        ]);
      })
    );

    const client = new AIClient({
      provider: 'openrouter',
      apiKey: 'or-test',
      model: 'qwen/qwen3-coder',
      rateLimitBaseDelay: 0.001,
      rateLimitMaxDelay: 0.002,
      rateLimitMaxRetries: 1
    });

    const ctx1 = makeContext('exec-retry-1');
    let out1 = '';
    await ExecutionContext.run(ctx1, async () => {
      for await (const c of await client.stream('retry-1')) out1 += c;
    });
    expect(out1).toBe('ok-1');
    expect(ctx1.costTracker.serialize().total_cost_usd).toBe(0.01);

    const ctx2 = makeContext('exec-retry-2');
    let out2 = '';
    await ExecutionContext.run(ctx2, async () => {
      for await (const c of await client.stream('retry-2')) out2 += c;
    });
    expect(out2).toBe('ok-2');
    expect(ctx2.costTracker.serialize().total_cost_usd).toBeNull();
  });
});
