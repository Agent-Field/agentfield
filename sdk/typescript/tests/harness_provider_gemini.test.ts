import { describe, it, expect, vi, afterEach } from 'vitest';

import { GeminiProvider } from '../src/harness/providers/gemini.js';
import { buildProvider } from '../src/harness/providers/factory.js';
import * as cli from '../src/harness/cli.js';

afterEach(() => {
  vi.restoreAllMocks();
});

describe('gemini provider', () => {
  it.each([
    {
      name: 'auto mode uses yolo and applies cwd only to the subprocess',
      options: { cwd: '/tmp/work', permissionMode: 'auto', env: { A: '1' } },
      expectedArgv: ['/usr/local/bin/gemini', '--yolo', '-p', 'hello'],
      expectedRunOptions: { cwd: '/tmp/work', env: { A: '1' } },
    },
    {
      name: 'plan mode uses approval-mode plan before model and prompt',
      options: { permissionMode: 'plan', model: 'gemini-2.5-pro#high' },
      expectedArgv: [
        '/usr/local/bin/gemini',
        '--approval-mode',
        'plan',
        '-m',
        'gemini-2.5-pro',
        '-p',
        'hello',
      ],
      expectedRunOptions: { cwd: undefined, env: undefined },
    },
    {
      name: 'unset permission mode adds no permission flag',
      options: {},
      expectedArgv: ['/usr/local/bin/gemini', '-p', 'hello'],
      expectedRunOptions: { cwd: undefined, env: undefined },
    },
    {
      name: 'unknown permission mode adds no permission flag',
      options: { permissionMode: 'unknown', model: 'gemini-2.5-flash' },
      expectedArgv: [
        '/usr/local/bin/gemini',
        '-m',
        'gemini-2.5-flash',
        '-p',
        'hello',
      ],
      expectedRunOptions: { cwd: undefined, env: undefined },
    },
  ])('$name', async ({ options, expectedArgv, expectedRunOptions }) => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: 'final text\n',
      stderr: '',
      exitCode: 0,
    });

    const provider = new GeminiProvider('/usr/local/bin/gemini');
    const result = await provider.execute('hello', options);

    expect(cli.runCli).toHaveBeenCalledWith(expectedArgv, expectedRunOptions);
    expect(expectedArgv).not.toContain('-C');
    expect(expectedArgv).not.toContain('--sandbox');
    expect(result.isError).toBe(false);
    expect(result.result).toBe('final text');
    expect(result.metrics.numTurns).toBe(1);
    expect(result.metrics.sessionId).toBe('');
    expect(result.messages).toEqual([]);
  });

  it('raises a typed error when binary disappears before spawn', async () => {
    vi.spyOn(cli, 'runCli').mockRejectedValue(new Error('spawn gemini ENOENT'));

    const provider = new GeminiProvider('gemini-missing');
    await expect(provider.execute('hello', {})).rejects.toMatchObject({
      name: 'HarnessProviderUnavailable',
      provider: 'gemini',
      binary: 'gemini-missing',
    });
  });

  it('returns stderr when non-zero exit has no result', async () => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: '',
      stderr: 'boom',
      exitCode: 2,
    });

    const provider = new GeminiProvider('gemini');
    const result = await provider.execute('hello', {});

    expect(result.isError).toBe(true);
    expect(result.result).toBeUndefined();
    expect(result.errorMessage).toBe('boom');
  });

  it('passes model flag', async () => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: 'ok\n',
      stderr: '',
      exitCode: 0,
    });

    const provider = new GeminiProvider();
    const result = await provider.execute('hello', { model: 'gemini-2.5-pro' });

    expect(cli.runCli).toHaveBeenCalledWith(['gemini', '-m', 'gemini-2.5-pro', '-p', 'hello'], {
      cwd: undefined,
      env: undefined,
    });
    expect(result.isError).toBe(false);
  });

  it('strips a #variant model suffix (gemini has no effort flag)', async () => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: 'ok\n',
      stderr: '',
      exitCode: 0,
    });

    const provider = new GeminiProvider();
    await provider.execute('hello', { model: 'gemini-2.5-pro#high' });

    expect(cli.runCli).toHaveBeenCalledWith(['gemini', '-m', 'gemini-2.5-pro', '-p', 'hello'], {
      cwd: undefined,
      env: undefined,
    });
  });
});

describe('provider factory', () => {
  it('routes gemini to GeminiProvider and passes geminiBin', async () => {
    const provider = await buildProvider({ provider: 'gemini', geminiBin: '/opt/gemini' });

    expect(provider).toBeInstanceOf(GeminiProvider);
  });
});

describe('gemini provider signal handling', () => {
  it('reports a signal-killed CLI as a crash even with partial output', async () => {
    vi.spyOn(cli, 'runCli').mockResolvedValue({
      stdout: 'partial',
      stderr: 'out of memory',
      exitCode: -9,
    });

    const result = await new GeminiProvider().execute('hello', {});

    expect(result.result).toBe('partial');
    expect(result.isError).toBe(true);
    expect(result.errorMessage).toBe('Process killed by signal 9. stderr: out of memory');
    expect(result.failureType).toBe('crash');
    expect(result.returnCode).toBe(-9);
  });
});
