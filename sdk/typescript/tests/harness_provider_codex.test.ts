import { describe, it, expect, vi, afterEach } from 'vitest';

import { parseJsonl, extractFinalText } from '../src/harness/cli.js';
import { CodexProvider } from '../src/harness/providers/codex.js';
import { buildProvider } from '../src/harness/providers/factory.js';
import * as cli from '../src/harness/cli.js';

afterEach(() => {
  vi.restoreAllMocks();
});

describe('harness cli', () => {
  it('parseJsonl parses valid lines and skips invalid ones', () => {
    const events = parseJsonl('{"type":"thread.started"}\ninvalid\n{"type":"result","result":"ok"}\n');

    expect(events).toEqual([
      { type: 'thread.started' },
      { type: 'result', result: 'ok' },
    ]);
  });

  it('parseJsonl returns empty list for empty input', () => {
    expect(parseJsonl('')).toEqual([]);
    expect(parseJsonl('\n\n')).toEqual([]);
  });

  it('extractFinalText returns latest matching text', () => {
    const text = extractFinalText([
      { type: 'assistant', content: 'first' },
      { type: 'item.completed', item: { type: 'agent_message', text: 'codex text' } },
      { type: 'result', result: 'final text' },
    ]);

    expect(text).toBe('final text');
  });

  it('extractFinalText returns undefined for empty input', () => {
    expect(extractFinalText([])).toBeUndefined();
  });
});

describe('codex provider', () => {
  it('builds command with cwd/full-auto and maps results', async () => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: '{"type":"thread.started","thread_id":"thread-1"}\n{"type":"turn.completed","text":"done"}\n',
      stderr: '',
      exitCode: 0,
    });

    const provider = new CodexProvider('/usr/local/bin/codex');
    const result = await provider.execute('hello', {
      cwd: '/tmp/work',
      permissionMode: 'auto',
      env: { A: '1' },
    });

    expect(cli.runCli).toHaveBeenCalledWith(
      ['/usr/local/bin/codex', 'exec', '--json', '-C', '/tmp/work', '--full-auto', 'hello'],
      { cwd: '/tmp/work', env: { A: '1' } }
    );
    expect(result.isError).toBe(false);
    expect(result.result).toBe('done');
    expect(result.metrics.numTurns).toBe(1);
    expect(result.metrics.sessionId).toBe('thread-1');
    expect(result.messages).toHaveLength(2);
  });

  it('passes the model via -m and a #variant suffix as model_reasoning_effort', async () => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: '{"type":"turn.completed","text":"ok"}\n',
      stderr: '',
      exitCode: 0,
    });

    const provider = new CodexProvider();
    const result = await provider.execute('hello', { model: 'gpt-5.3-codex#high' });

    expect(cli.runCli).toHaveBeenCalledWith(
      ['codex', 'exec', '--json', '-m', 'gpt-5.3-codex', '-c', 'model_reasoning_effort=high', 'hello'],
      { cwd: undefined, env: undefined }
    );
    expect(result.metrics.model).toBe('gpt-5.3-codex');
  });

  it('lets an explicit variant option win over the model suffix', async () => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: '{"type":"turn.completed","text":"ok"}\n',
      stderr: '',
      exitCode: 0,
    });

    const provider = new CodexProvider();
    await provider.execute('hello', { model: 'gpt-5.3-codex#low', variant: 'max' });

    expect(cli.runCli).toHaveBeenCalledWith(
      ['codex', 'exec', '--json', '-m', 'gpt-5.3-codex', '-c', 'model_reasoning_effort=max', 'hello'],
      { cwd: undefined, env: undefined }
    );
  });

  it('passes a bare model via -m with no effort config', async () => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: '{"type":"turn.completed","text":"ok"}\n',
      stderr: '',
      exitCode: 0,
    });

    const provider = new CodexProvider();
    await provider.execute('hello', { model: 'gpt-5.5' });

    expect(cli.runCli).toHaveBeenCalledWith(
      ['codex', 'exec', '--json', '-m', 'gpt-5.5', 'hello'],
      { cwd: undefined, env: undefined }
    );
  });

  it('raises a typed error when binary disappears before spawn', async () => {
    vi.spyOn(cli, 'runCli').mockRejectedValue(new Error('spawn codex ENOENT'));

    const provider = new CodexProvider('codex-missing');
    await expect(provider.execute('hello', {})).rejects.toMatchObject({
      name: 'HarnessProviderUnavailable',
      provider: 'codex',
      binary: 'codex-missing',
    });
  });

  it('returns stderr when non-zero exit has no result', async () => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: '{"type":"thread.started","thread_id":"thread-1"}\n',
      stderr: 'boom',
      exitCode: 2,
    });

    const provider = new CodexProvider('codex');
    const result = await provider.execute('hello', {});

    expect(result.isError).toBe(true);
    expect(result.result).toBeUndefined();
    expect(result.errorMessage).toBe('boom');
  });

  it('extracts token usage from turn.completed events into metrics', async () => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: [
        '{"type":"thread.started","thread_id":"thread-1"}',
        '{"type":"turn.completed","text":"done","usage":{"input_tokens":10,"output_tokens":5,"cached_input_tokens":3}}',
      ].join('\n') + '\n',
      stderr: '',
      exitCode: 0,
    });

    const provider = new CodexProvider('codex');
    const result = await provider.execute('hello', {});

    expect(result.isError).toBe(false);
    expect(result.metrics.inputTokens).toBe(10);
    expect(result.metrics.outputTokens).toBe(5);
    expect(result.metrics.cacheReadTokens).toBe(3);
    expect(result.metrics.totalTokens).toBe(15);
  });

  it('uses the last usage event and supports nested turn/item usage payloads', async () => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: [
        '{"type":"turn.completed","usage":{"input_tokens":4,"output_tokens":2}}',
        '{"type":"turn.completed","turn":{"usage":{"input_tokens":20,"output_tokens":8,"cache_read_input_tokens":6,"cache_creation_input_tokens":2}}}',
      ].join('\n') + '\n',
      stderr: '',
      exitCode: 0,
    });

    const provider = new CodexProvider('codex');
    const result = await provider.execute('hello', {});

    expect(result.metrics.inputTokens).toBe(20);
    expect(result.metrics.outputTokens).toBe(8);
    expect(result.metrics.cacheReadTokens).toBe(6);
    expect(result.metrics.cacheCreationTokens).toBe(2);
    expect(result.metrics.totalTokens).toBe(28);
  });

  it('leaves token metrics undefined when no usage is reported', async () => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: '{"type":"turn.completed","text":"done"}\n',
      stderr: '',
      exitCode: 0,
    });

    const provider = new CodexProvider('codex');
    const result = await provider.execute('hello', {});

    expect(result.metrics.inputTokens).toBeUndefined();
    expect(result.metrics.outputTokens).toBeUndefined();
    expect(result.metrics.cacheReadTokens).toBeUndefined();
    expect(result.metrics.cacheCreationTokens).toBeUndefined();
    expect(result.metrics.totalTokens).toBeUndefined();
  });
});

describe('provider factory', () => {
  it('routes codex to CodexProvider and passes codexBin', async () => {
    const provider = await buildProvider({ provider: 'codex', codexBin: '/opt/codex' });

    expect(provider).toBeInstanceOf(CodexProvider);
  });
});

describe('codex provider signal handling', () => {
  it('reports a signal-killed CLI as a crash even with partial output', async () => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: '{"type":"item.completed","item":{"type":"agent_message","text":"partial"}}\n',
      stderr: 'out of memory',
      exitCode: -9,
    });

    const result = await new CodexProvider().execute('hello', {});

    expect(result.result).toBe('partial');
    expect(result.isError).toBe(true);
    expect(result.errorMessage).toBe('Process killed by signal 9. stderr: out of memory');
    expect(result.failureType).toBe('crash');
    expect(result.returnCode).toBe(-9);
  });
});
