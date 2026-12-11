import { afterEach, describe, expect, it, vi } from 'vitest';
import { StatelessRateLimiter } from '../src/ai/RateLimiter.js';

const extract = (value: string, extra: Record<string, unknown> = {}) =>
  (new StatelessRateLimiter() as any)._extractRetryAfter({
    response: { headers: { 'Retry-After': value } },
    ...extra
  });

describe('Retry-After as an HTTP date', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it.each([
    'Wed, 21 Oct 2026 07:29:00 GMT',
    'Wednesday, 21-Oct-26 07:29:00 GMT',
    'Wed Oct 21 07:29:00 2026'
  ])('returns the seconds until %s', (value) => {
    vi.useFakeTimers({ now: Date.UTC(2026, 9, 21, 7, 28, 0) });

    expect(extract(value)).toBe(60);
  });

  it('falls back to the retryAfter attribute when the date has passed', () => {
    vi.useFakeTimers({ now: Date.UTC(2026, 9, 21, 7, 30, 0) });

    expect(extract('Wed, 21 Oct 2026 07:29:00 GMT', { retryAfter: 5 })).toBe(5);
  });

  it.each(['soon', 'Wed, not a date'])('ignores %s', (value) => {
    expect(extract(value)).toBeUndefined();
  });
});
