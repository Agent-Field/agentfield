/**
 * Chat-completions audio format support (#584).
 *
 * OpenRouter's chat-completions audio modality only ever delivers pcm16:
 * OpenAI rejects a non-pcm16 `audio.format` while streaming, and the OpenRouter
 * gateway rejects an audio completion that is not streamed at all. pcm16 — and
 * wav, which is pcm16 re-wrapped into a RIFF/WAVE container client-side — are
 * the only formats this route can serve; anything else must fail locally,
 * before a request is spent on a 400.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { OpenRouterMediaProvider } from '../src/ai/OpenRouterMediaProvider.js';
import { MediaProviderError } from '../src/ai/MediaProvider.js';

const originalFetch = globalThis.fetch;
let mockFetch: ReturnType<typeof vi.fn>;

beforeEach(() => {
  mockFetch = vi.fn();
  globalThis.fetch = mockFetch;
});

afterEach(() => {
  globalThis.fetch = originalFetch;
});

/** Provider routed to chat-completions (gpt-audio family), metadata pre-seeded. */
function chatAudioProvider(): OpenRouterMediaProvider {
  const provider = new OpenRouterMediaProvider({ apiKey: 'test-key' });
  provider.seedModelMeta('openai/gpt-audio-mini', ['text', 'audio'], ['text']);
  return provider;
}

/** A fetch result whose body streams the given chunks, like an SSE response. */
function streamingResponse(chunks: string[]) {
  const encoder = new TextEncoder();
  let i = 0;
  const reader = {
    read: vi.fn().mockImplementation(async () => {
      if (i < chunks.length) return { done: false, value: encoder.encode(chunks[i++]) };
      return { done: true, value: undefined };
    }),
  };
  return { ok: true, body: { getReader: () => reader } };
}

function sentBody(call = 0): Record<string, any> {
  return JSON.parse(mockFetch.mock.calls[call][1].body);
}

describe('generateAudio format support (#584)', () => {
  it('wires wav as streamed pcm16 and returns a RIFF/WAVE container', async () => {
    mockFetch.mockResolvedValueOnce(
      streamingResponse([
        'data: {"choices":[{"delta":{"audio":{"data":"AAAAAAAA"}}}]}\n\n',
        'data: [DONE]\n\n',
      ])
    );

    const resp = await chatAudioProvider().generateAudio({
      text: 'hello',
      model: 'openai/gpt-audio-mini',
      voice: 'nova',
      format: 'wav',
    });

    const body = sentBody();
    expect(body.stream).toBe(true);
    expect(body.audio.format).toBe('pcm16');

    expect(resp.audio!.format).toBe('wav');
    const wav = Buffer.from(resp.audio!.data!, 'base64');
    expect(wav.subarray(0, 4).toString()).toBe('RIFF');
    expect(wav.subarray(8, 12).toString()).toBe('WAVE');
  });

  it('keeps pcm16 on the streaming path with the caller voice', async () => {
    mockFetch.mockResolvedValueOnce(
      streamingResponse([
        'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n',
        'data: {"choices":[{"delta":{"audio":{"data":"AAAA"}}}]}\n\n',
        'data: [DONE]\n\n',
      ])
    );

    const resp = await chatAudioProvider().generateAudio({
      text: 'hello',
      model: 'openai/gpt-audio-mini',
      voice: 'nova',
      format: 'pcm16',
    });

    const body = sentBody();
    expect(body.stream).toBe(true);
    expect(body.audio).toEqual({ voice: 'nova', format: 'pcm16' });

    expect(resp.text).toBe('Hi');
    expect(resp.audio!.data).toBe('AAAA');
    expect(resp.audio!.format).toBe('pcm16');
  });

  for (const format of ['mp3', 'flac', 'opus']) {
    it(`refuses ${format} before issuing a request`, async () => {
      const err: unknown = await chatAudioProvider()
        .generateAudio({
          text: 'hello',
          model: 'openai/gpt-audio-mini',
          voice: 'nova',
          format,
        })
        .then(
          () => new Error('expected generateAudio to reject'),
          (e: unknown) => e
        );

      expect(err).toBeInstanceOf(MediaProviderError);
      // The message must name what was asked for and what is actually served.
      const message = (err as Error).message;
      expect(message).toContain(`"${format}" is not available`);
      expect(message).toContain('pcm16');
      expect(message).toContain('wav');
      expect(mockFetch).not.toHaveBeenCalled();
    });
  }
});

describe('generateAudio SSE body decoding', () => {
  /** A real Response over a ReadableStream, so production reads res.body. */
  function streamedResponse(chunks: Uint8Array[]): Response {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(chunk);
        controller.close();
      },
    });
    return new Response(stream, { status: 200 });
  }

  it('reassembles a multi-byte character split across body chunks', async () => {
    // Transcript text whose non-ASCII characters straddle chunk boundaries: a
    // per-chunk decode would emit U+FFFD where the byte sequence was cut.
    const spoken = 'répétez après moi 🎧';
    const sse =
      `data: ${JSON.stringify({ choices: [{ delta: { content: spoken, audio: { data: 'AAAA' } } }] })}\n\n` +
      'data: [DONE]\n\n';
    const bytes = new TextEncoder().encode(sse);
    // Slice into 7-byte chunks — small enough that the 2-byte é and the 4-byte
    // emoji are guaranteed to be cut mid-sequence.
    const chunks: Uint8Array[] = [];
    for (let i = 0; i < bytes.length; i += 7) chunks.push(bytes.slice(i, i + 7));
    expect(chunks.length).toBeGreaterThan(1);

    mockFetch.mockResolvedValueOnce(streamedResponse(chunks));

    const resp = await chatAudioProvider().generateAudio({
      text: 'hello',
      model: 'openai/gpt-audio-mini',
      format: 'pcm16',
    });

    expect(resp.text).toBe(spoken);
    expect(resp.text).not.toContain('�');
    expect(resp.audio!.data).toBe('AAAA');
  });
});

describe('generateAudio in-band SSE errors', () => {
  // OpenRouter reports mid-stream failures as data: {"error": ...} on HTTP 200.
  // The event has no choices. Dropping it returns empty or truncated audio.
  const errEvent = JSON.stringify({
    error: { code: 429, message: 'upstream rate limited' },
  });

  async function audioError(chunks: string[]): Promise<unknown> {
    mockFetch.mockResolvedValueOnce(streamingResponse(chunks));
    return chatAudioProvider()
      .generateAudio({
        text: 'hello',
        model: 'openai/gpt-audio-mini',
        format: 'pcm16',
      })
      .then(
        (resp) => new Error(`expected rejection, got audio=${resp.audio?.data ?? 'none'}`),
        (e: unknown) => e
      );
  }

  it('rejects an error-only stream instead of returning empty audio', async () => {
    const err = await audioError([`data: ${errEvent}\n\n`, 'data: [DONE]\n\n']);
    expect(err).toBeInstanceOf(MediaProviderError);
    const message = (err as Error).message;
    expect(message).toContain('stream failed');
    expect(message).toContain('upstream rate limited');
    expect(message).toContain('429');
  });

  it('rejects when the error arrives after a partial audio chunk', async () => {
    const err = await audioError([
      'data: {"choices":[{"delta":{"audio":{"data":"QUJD"}}}]}\n\n',
      `data: ${errEvent}\n\n`,
      'data: [DONE]\n\n',
    ]);
    expect(err).toBeInstanceOf(MediaProviderError);
    expect((err as Error).message).toContain('upstream rate limited');
  });

  it('rejects an error event that arrives without a trailing newline', async () => {
    const err = await audioError([`data: ${errEvent}`]);
    expect(err).toBeInstanceOf(MediaProviderError);
    expect((err as Error).message).toContain('upstream rate limited');
  });

  it('rejects a string error payload', async () => {
    const err = await audioError(['data: {"error":"overloaded"}\n\n', 'data: [DONE]\n\n']);
    expect(err).toBeInstanceOf(MediaProviderError);
    expect((err as Error).message).toContain('overloaded');
    expect((err as Error).message).toContain('stream failed');
  });

  it('cancels the response body when an error event ends the stream early', async () => {
    const encoder = new TextEncoder();
    const cancel = vi.fn(async () => undefined);
    // The stream stays open after the error event, like a live connection.
    const reads = [
      { done: false, value: encoder.encode(`data: ${errEvent}\n\n`) },
      new Promise<never>(() => undefined),
    ];
    let i = 0;
    const reader = { read: vi.fn(() => Promise.resolve(reads[i++])), cancel };
    mockFetch.mockResolvedValueOnce({ ok: true, body: { getReader: () => reader } });

    const err = await chatAudioProvider()
      .generateAudio({ text: 'hello', model: 'openai/gpt-audio-mini', format: 'pcm16' })
      .then(
        () => new Error('expected rejection'),
        (e: unknown) => e
      );

    expect(err).toBeInstanceOf(MediaProviderError);
    expect(cancel).toHaveBeenCalledTimes(1);
    expect(reader.read).toHaveBeenCalledTimes(1);
  });

  // Remaining detail branches: a JSON number/boolean is neither a string nor an
  // object; an object may carry only a message, only a code, or neither.
  it.each([
    {
      name: 'a numeric error payload',
      payload: '{"error":429}',
      includes: ['429'],
      excludes: ['(code'],
    },
    {
      name: 'an object error with a message and no code',
      payload: '{"error":{"message":"upstream busy"}}',
      includes: ['upstream busy'],
      excludes: ['(code'],
    },
    {
      name: 'an object error with a code and no message',
      payload: '{"error":{"code":503}}',
      includes: ['code 503'],
      excludes: ['upstream'],
    },
    {
      name: 'an object error with neither message nor code',
      payload: '{"error":{}}',
      includes: ['unknown error'],
      excludes: ['(code'],
    },
  ])('rejects $name', async ({ payload, includes, excludes }) => {
    const err = await audioError([`data: ${payload}\n\n`, 'data: [DONE]\n\n']);
    expect(err).toBeInstanceOf(MediaProviderError);
    const message = (err as Error).message;
    expect(message).toContain('stream failed');
    for (const part of includes) expect(message).toContain(part);
    for (const part of excludes) expect(message).not.toContain(part);
  });
});
