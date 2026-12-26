import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  DEFAULT_TRIP_DURATION_MS,
  getCircuitState,
  isQuotaError,
  resolveTripDurationMs,
  tripCircuit,
  tripDurationFor,
  tripMsFor,
} from "../src/circuit-breaker.js";
import { RequestShapeError, UpstreamError } from "../src/upstream-error.js";

class FakeKv {
  private store = new Map<string, { value: string; expiresAt: number | null }>();
  constructor(private now: () => number = () => Date.now()) {}

  async get(key: string): Promise<string | null> {
    const entry = this.store.get(key);
    if (!entry) return null;
    if (entry.expiresAt !== null && entry.expiresAt <= this.now()) {
      this.store.delete(key);
      return null;
    }
    return entry.value;
  }

  async put(
    key: string,
    value: string,
    opts?: { expirationTtl?: number },
  ): Promise<void> {
    const expiresAt =
      opts?.expirationTtl !== undefined ? this.now() + opts.expirationTtl * 1000 : null;
    this.store.set(key, { value, expiresAt });
  }

  // Test helpers — not part of the KVNamespace surface
  raw(key: string): string | undefined {
    return this.store.get(key)?.value;
  }
  size(): number {
    return this.store.size;
  }
}

const fakeKv = (now?: () => number) =>
  new FakeKv(now) as unknown as KVNamespace & { raw(k: string): string | undefined; size(): number };

describe("isQuotaError", () => {
  it("true-positives quota / rate-limit signals", () => {
    expect(isQuotaError(new Error("RESOURCE_EXHAUSTED: quota exceeded"))).toBe(true);
    expect(isQuotaError(new Error("429 Too Many Requests"))).toBe(true);
    expect(isQuotaError(new Error("rate limit exceeded"))).toBe(true);
    expect(isQuotaError(new Error("Rate-Limit: 0 remaining"))).toBe(true);
    expect(isQuotaError(new Error("daily limit exceeded"))).toBe(true);
    expect(isQuotaError(new Error("neurons exhausted for today"))).toBe(true);
    expect(isQuotaError("HTTP 429: Too Many Requests")).toBe(true);
  });

  it("true-negatives transient / non-quota errors", () => {
    expect(isQuotaError(new Error("ECONNRESET"))).toBe(false);
    expect(isQuotaError(new Error("fetch failed: timeout"))).toBe(false);
    expect(isQuotaError(new Error("500 Internal Server Error"))).toBe(false);
    expect(isQuotaError(new Error("max_tokens exceeded"))).toBe(false); // "exceeded" alone is not enough
    expect(isQuotaError(new Error("validation failed"))).toBe(false);
    expect(isQuotaError(null)).toBe(false);
    expect(isQuotaError(undefined)).toBe(false);
    expect(isQuotaError("")).toBe(false);
  });

  it("does not false-positive on 429 substring inside arbitrary numbers", () => {
    // "1429" or "4290" should not match
    expect(isQuotaError(new Error("processed 1429 tokens"))).toBe(false);
    expect(isQuotaError(new Error("response was 4290 bytes"))).toBe(false);
  });
});

describe("isQuotaError pins each signal on its own", () => {
  it.each([
    "RESOURCE_EXHAUSTED",
    "Quota hit",
    "rate limit",
    "rate-limit",
    "RateLimit",
    "Too Many Requests",
    "neurons exhausted",
    "neuron limit reached",
    "used up your daily free allocation of 10,000 neurons",
    "429",
    "status: 429",
    "(429)",
    "[429]",
    "code 429.",
    "usage exceeded",
    "daily cap exceeded",
    "limit was exceeded",
  ])("counts %j as quota", (message) => {
    expect(isQuotaError(new Error(message))).toBe(true);
  });

  it.each([
    "Capacity temporarily exceeded",
    "exceeded",
    "x429",
    "429x",
    "internal error",
  ])("does not count %j as quota", (message) => {
    expect(isQuotaError(new Error(message))).toBe(false);
  });

  it("reads a plain string thrown in place of an Error", () => {
    expect(isQuotaError("quota")).toBe(true);
  });

  it("never counts a request-shape error, whatever it says", () => {
    expect(isQuotaError(new RequestShapeError("quota rate limit 429"))).toBe(false);
  });

  it("answers an HTTP 429 by its status", () => {
    expect(isQuotaError(new UpstreamError("groq", 429, "ok"))).toBe(true);
  });

  it("answers another HTTP status by its status, not its words", () => {
    expect(isQuotaError(new UpstreamError("groq", 500, "quota"))).toBe(false);
  });

  it("reads an HTTP 403 by its wording when it names a quota", () => {
    const error = new UpstreamError("gemini", 403, "RESOURCE_EXHAUSTED");
    expect(isQuotaError(error)).toBe(true);
  });

  it("reads an HTTP 403 refusal with no quota words as no quota", () => {
    expect(isQuotaError(new UpstreamError("gemini", 403, "permission denied")))
      .toBe(false);
  });
});

describe("getCircuitState", () => {
  it("returns closed when KV is undefined (dev / unbound)", async () => {
    const state = await getCircuitState("workers-ai", undefined);
    expect(state).toEqual({ open: false });
  });

  it("returns closed when no record exists", async () => {
    const kv = fakeKv();
    expect(await getCircuitState("gemini", kv)).toEqual({ open: false });
  });

  it("returns open with until/reason when an unexpired record exists", async () => {
    const kv = fakeKv();
    await tripCircuit("workers-ai", kv, 60_000, "RESOURCE_EXHAUSTED");
    const state = await getCircuitState("workers-ai", kv);
    expect(state.open).toBe(true);
    expect(state.until).toBeGreaterThan(Date.now());
    expect(state.reason).toContain("RESOURCE_EXHAUSTED");
  });

  it("returns closed when the stored record is past `until` (even if not yet purged)", async () => {
    const kv = fakeKv();
    const past = Date.now() - 1000;
    await kv.put(
      "circuit:gemini",
      JSON.stringify({ openedAt: past - 60_000, until: past, reason: "expired" }),
    );
    expect(await getCircuitState("gemini", kv)).toEqual({ open: false });
  });

  it("returns closed when the stored JSON is malformed", async () => {
    const kv = fakeKv();
    await kv.put("circuit:workers-ai", "not json");
    expect(await getCircuitState("workers-ai", kv)).toEqual({ open: false });
  });

  it("returns closed when the stored record is missing `until`", async () => {
    const kv = fakeKv();
    await kv.put("circuit:workers-ai", JSON.stringify({ openedAt: Date.now(), reason: "x" }));
    expect(await getCircuitState("workers-ai", kv)).toEqual({ open: false });
  });

  it("degrades to closed when KV.get throws (infra blip — don't block traffic)", async () => {
    const kv: KVNamespace = {
      get: async () => {
        throw new Error("KV upstream timeout");
      },
    } as unknown as KVNamespace;
    expect(await getCircuitState("gemini", kv)).toEqual({ open: false });
  });
});

describe("tripCircuit", () => {
  it("no-ops when KV is undefined", async () => {
    await expect(tripCircuit("workers-ai", undefined, 60_000, "reason")).resolves.toBeUndefined();
  });

  it("writes a record with openedAt/until/reason", async () => {
    const kv = fakeKv();
    const before = Date.now();
    await tripCircuit("workers-ai", kv, 3600_000, "Gemini RESOURCE_EXHAUSTED");
    const stored = (kv as unknown as FakeKv).raw("circuit:workers-ai");
    expect(stored).toBeTruthy();
    const parsed = JSON.parse(stored!);
    expect(parsed.openedAt).toBeGreaterThanOrEqual(before);
    expect(parsed.until).toBe(parsed.openedAt + 3600_000);
    expect(parsed.reason).toBe("Gemini RESOURCE_EXHAUSTED");
  });

  it("re-tripping replaces the record (extends the window)", async () => {
    const kv = fakeKv();
    await tripCircuit("gemini", kv, 60_000, "first");
    const first = JSON.parse((kv as unknown as FakeKv).raw("circuit:gemini")!);
    await new Promise((r) => setTimeout(r, 5)); // let clock advance
    await tripCircuit("gemini", kv, 120_000, "second");
    const second = JSON.parse((kv as unknown as FakeKv).raw("circuit:gemini")!);
    expect(second.openedAt).toBeGreaterThan(first.openedAt);
    expect(second.until).toBeGreaterThan(first.until);
    expect(second.reason).toBe("second");
  });

  it("bounds the reason to 500 chars (keeps KV value small)", async () => {
    const kv = fakeKv();
    const huge = "x".repeat(5000);
    await tripCircuit("workers-ai", kv, 60_000, huge);
    const parsed = JSON.parse((kv as unknown as FakeKv).raw("circuit:workers-ai")!);
    expect(parsed.reason.length).toBe(500);
  });

  it("silently swallows KV.put failures (degrades to today's behavior)", async () => {
    const kv: KVNamespace = {
      put: async () => {
        throw new Error("KV write failed");
      },
    } as unknown as KVNamespace;
    await expect(tripCircuit("gemini", kv, 60_000, "reason")).resolves.toBeUndefined();
  });
});

describe("resolveTripDurationMs", () => {
  it("returns the default when env var is unset", () => {
    expect(resolveTripDurationMs(undefined)).toBe(DEFAULT_TRIP_DURATION_MS);
  });

  it("returns the parsed value when valid", () => {
    expect(resolveTripDurationMs("1800000")).toBe(1800000);
  });

  it("falls back to default on non-numeric / non-positive input", () => {
    expect(resolveTripDurationMs("garbage")).toBe(DEFAULT_TRIP_DURATION_MS);
    expect(resolveTripDurationMs("0")).toBe(DEFAULT_TRIP_DURATION_MS);
    expect(resolveTripDurationMs("-100")).toBe(DEFAULT_TRIP_DURATION_MS);
  });

  it("caps at 24h to prevent a typo from locking a tier for a week", () => {
    const week = 7 * 24 * 60 * 60 * 1000;
    expect(resolveTripDurationMs(String(week))).toBe(24 * 60 * 60 * 1000);
  });
});

describe("end-to-end: trip then read", () => {
  let kv: KVNamespace;
  beforeEach(() => {
    kv = fakeKv();
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-05-22T12:00:00Z"));
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it("read returns open immediately after trip, closed after `until` passes", async () => {
    await tripCircuit("workers-ai", kv, 60_000, "RESOURCE_EXHAUSTED");

    const opened = await getCircuitState("workers-ai", kv);
    expect(opened.open).toBe(true);
    expect(opened.until).toBe(Date.parse("2026-05-22T12:01:00Z"));

    vi.setSystemTime(new Date("2026-05-22T12:00:59Z"));
    expect((await getCircuitState("workers-ai", kv)).open).toBe(true);

    vi.setSystemTime(new Date("2026-05-22T12:01:01Z"));
    expect((await getCircuitState("workers-ai", kv)).open).toBe(false);
  });
});

describe("tripDurationFor", () => {
  const HOUR = 60 * 60 * 1000;
  // Real messages from the CIRCUIT records on 2026-11-02.
  it("trips daily and billing limits for the full window", () => {
    expect(
      tripDurationFor(
        'OpenRouter 429: {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day"}}',
        HOUR,
      ),
    ).toBe(HOUR);
    expect(tripDurationFor('Cerebras 402: {"message":"Payment required to access this resource. Visit your billing tab."}', HOUR)).toBe(HOUR);
    expect(tripDurationFor("Gemini 429 RESOURCE_EXHAUSTED quotaId GenerateRequestsPerDayPerProjectPerModel-FreeTier", HOUR)).toBe(HOUR);
    expect(tripDurationFor("Workers AI: neurons exhausted for today", HOUR)).toBe(HOUR);
  });

  it("trips Workers AI's spent day for the window, not its capacity blip", () => {
    const spent =
      "3036: You have used up your daily free allocation of 10,000 neurons. " +
      "Please upgrade to Cloudflare's Workers Paid plan if you would like to " +
      "continue usage.";
    const busy = "3040: Capacity temporarily exceeded, please try again.";

    const trips = [spent, busy].map((m) => tripMsFor(new Error(m), HOUR));

    expect(trips).toEqual([HOUR, 0]);
  });

  it("trips a per-minute limit only as long as the provider says", () => {
    expect(
      tripDurationFor(
        "Groq 429: Rate limit reached for model openai/gpt-oss-120b on tokens per minute (TPM): Limit 8000, Used 6000, Requested 6500. Please try again in 9.5s.",
        HOUR,
      ),
    ).toBe(30 * 1000); // 10.5s, floored at 30s
    expect(
      tripDurationFor('Gemini 429 RESOURCE_EXHAUSTED GenerateRequestsPerMinutePerProjectPerModel-FreeTier "retryDelay": "47s"', HOUR),
    ).toBe(48 * 1000);
    expect(tripDurationFor("Groq 429 tokens per minute (TPM). Please try again in 1m30.5s", HOUR)).toBe(91.5 * 1000);
    expect(tripDurationFor("429 requests per minute exceeded", HOUR)).toBe(60 * 1000);
    expect(tripDurationFor("429 TPM limit. Please try again in 20m", HOUR)).toBe(5 * 60 * 1000); // capped
  });

  it("reads the window before billing links (Groq's per-minute 413)", () => {
    expect(
      tripDurationFor(
        'Groq 413: {"error":{"message":"Request too large for model `openai/gpt-oss-120b` in organization `org_x` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 8936, please reduce your message size and try again. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing","type":"tokens","code":"rate_limit_exceeded"}}',
        HOUR,
      ),
    ).toBe(60 * 1000);
  });

  it("gives a bare 429 two minutes", () => {
    expect(
      tripDurationFor('Mistral 429: {"object":"error","message":"Rate limit exceeded","type":"rate_limited","code":"1300"}', HOUR),
    ).toBe(2 * 60 * 1000);
  });

  it("never exceeds the configured window", () => {
    expect(tripDurationFor("Mistral 429 Rate limit exceeded", 60 * 1000)).toBe(60 * 1000);
  });
});

describe("tripMsFor", () => {
  const HOUR = 60 * 60 * 1000;

  it("keeps a stated daily limit for the whole window despite a short Retry-After", () => {
    const err = new UpstreamError("OpenRouter", 429, "Rate limit exceeded: free-models-per-day", 60_000);

    expect(tripMsFor(err, HOUR)).toBe(HOUR);
  });

  it("trips a bad key or an empty account for the whole window", () => {
    expect(tripMsFor(new UpstreamError("Mistral", 401, "Unauthorized"), HOUR)).toBe(HOUR);
    expect(tripMsFor(new UpstreamError("Cerebras", 402, "Payment Required"), HOUR)).toBe(HOUR);
  });

  it("never trips on a server error, even one that mentions a rate limit", () => {
    const err = new UpstreamError("Groq", 503, "upstream rate limit service unavailable");

    expect(tripMsFor(err, HOUR)).toBe(0);
  });
});
