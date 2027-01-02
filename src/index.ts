/**
 * fortune-llm — Anthropic-Messages-API-compatible gateway for Cloudflare
 * Workers. Routes to free backends by default (Workers AI, then Gemini)
 * and fails loudly when the free chain is exhausted. Paid Anthropic is
 * available only via explicit `metadata.fortune_route="anthropic"`.
 *
 * Routes:
 *   GET  /healthz         — liveness probe (no auth)
 *   POST /v1/messages     — runs the routed fallback chain
 *   *    /v1/*            — every other Anthropic endpoint forwarded only
 *                           when explicitly opted into Anthropic (legacy
 *                           endpoints like count_tokens / batches).
 */

import type {
  AnthropicMessageResponse,
  AnthropicMessagesRequest,
} from "./types.js";
import { authenticate } from "./auth.js";
import {
  decideRoute,
  estimateInputTokens,
  LONG_CONTEXT_THRESHOLD,
  type BackendKind,
  type RouteChain,
} from "./route.js";
import { forwardToAnthropic, MAX_OUTPUT_TOKENS } from "./anthropic.js";
import { callWorkersAi } from "./workers-ai.js";
import {
  callGeminiModels,
  resolveGeminiModels,
  DEFAULT_GEMINI_MODEL,
  DEFAULT_GEMINI_FALLBACK_MODELS,
  pinnedGeminiModel,
  resolveGeminiKeys,
} from "./gemini.js";
import { callGroq, DEFAULT_GROQ_MODEL } from "./groq.js";
import { callCerebras, DEFAULT_CEREBRAS_MODEL } from "./cerebras.js";
import {
  callGitHubModels,
  DEFAULT_GITHUB_MODELS_MODEL,
} from "./github-models.js";
import { callMistral, DEFAULT_MISTRAL_MODEL } from "./mistral.js";
import {
  callOpenRouter,
  resolveOpenRouterModels,
} from "./openrouter.js";
import {
  getCircuitState,
  isKeyError,
  resolveTripDurationMs,
  tripCircuit,
  tripMsFor,
  type CircuitState,
} from "./circuit-breaker.js";
import {
  computeCacheKey,
  isCacheable,
  readCache,
  resolveCacheTtlSeconds,
  writeCache,
} from "./cache.js";
import { saysSomething, synthesizeAnthropicSSE } from "./sse.js";
import { holdUntilFirstWords } from "./stream-gate.js";
import { onProviderAnswer } from "./answered.js";
import { extractOutputSchema } from "./structured-output.js";
import { schemaMismatch } from "./schema-check.js";
import { RequestShapeError } from "./upstream-error.js";
import { resolveProviderKey, usesCallerKey, type ByokProvider } from "./byok.js";
import {
  callerDeadline,
  chainBudgetMs,
  paidHasTime,
  streamIdleMs,
  tierLimitMs,
  TierTimeoutError,
  withTimeLimit,
} from "./time-limit.js";
import type { DailyStats, StatsEvent } from "./stats-do.js";
import type { CachedResponse } from "./cache-do.js";
// Re-export the DO classes so the Workers runtime can find them.
export { StatsDO } from "./stats-do.js";
export { CacheDO } from "./cache-do.js";
import {
  checkRateLimit,
  getRateLimitScope,
  resolveConsumerRateLimit,
  resolveRateLimitPerMin,
} from "./rate-limit.js";

interface Env {
  AI: { run(model: string, input: unknown): Promise<unknown> };
  ANTHROPIC_API_KEY?: string;
  /** Legacy single-key form for Gemini. */
  GEMINI_API_KEY?: string;
  /** Comma-separated multi-key form for Gemini. Each key gives independent quota. */
  GEMINI_API_KEYS?: string;
  /** Groq API key (https://console.groq.com/keys). Free tier with native tool use. */
  GROQ_API_KEY?: string;
  /** Cerebras API key (https://cloud.cerebras.ai/platform). Free tier, very fast. */
  CEREBRAS_API_KEY?: string;
  /** OpenRouter API key (https://openrouter.ai/keys). Free tier via :free models. */
  OPENROUTER_API_KEY?: string;
  /** GitHub Personal Access Token. Free tier via https://models.github.ai. */
  GITHUB_MODELS_API_KEY?: string;
  /** Mistral La Plateforme key. Free experimental tier — https://console.mistral.ai. */
  MISTRAL_API_KEY?: string;
  GATEWAY_TOKEN?: string;
  /** Optional second token for local runs and evals; never routes to paid Anthropic. */
  GATEWAY_DEV_TOKEN?: string;
  DEFAULT_OSS_MODEL?: string;
  DEFAULT_GEMINI_MODEL?: string;
  /** Comma-separated Gemini models tried after DEFAULT_GEMINI_MODEL's quota is spent. */
  GEMINI_FALLBACK_MODELS?: string;
  DEFAULT_GROQ_MODEL?: string;
  DEFAULT_CEREBRAS_MODEL?: string;
  DEFAULT_GITHUB_MODELS_MODEL?: string;
  DEFAULT_MISTRAL_MODEL?: string;
  /** Comma-separated OpenRouter model fallback list. */
  DEFAULT_OPENROUTER_MODELS?: string;
  // Per-backend circuit breaker, exact-match response cache, and per-IP
  // rate-limiting counters all share this KV namespace under different
  // key prefixes (`circuit:`, `cache:`, `rate:`). When unbound (e.g.
  // local dev), each subsystem no-ops gracefully.
  CIRCUIT?: KVNamespace;
  // Override the default circuit-breaker trip duration (1h, in ms).
  CIRCUIT_TRIP_DURATION_MS?: string;
  /** Cache TTL in seconds. Default 24h (86400). Set to 0 to disable. */
  CACHE_TTL_SECONDS?: string;
  /** Per-IP request cap per minute. Default 200. Set to 0 to disable. */
  RATE_LIMIT_PER_MIN?: string;
  /** Time all free tiers of one request may take together. Default 80 s. */
  CHAIN_TIME_LIMIT_MS?: string;
  /**
   * Comma-separated `x-fortune-consumer` names whose prompts the gateway
   * never routes on its own to a tier that may keep them (route.ts
   * MAY_KEEP_PROMPTS); a tier the caller pins is still honored.
   */
  PRIVATE_CONSUMERS?: string;
  /**
   * Durable Object that owns the stats counters. Atomic increments via
   * SQL UPSERT inside the DO actor — no lost updates, no read lag.
   * Optional only because tests-without-bindings shouldn't crash; in
   * prod this binding is always present.
   */
  STATS_DO?: DurableObjectNamespace;
  /**
   * Durable Object that owns the response cache. Strongly consistent
   * reads-after-writes — rapid-fire identical requests hit the cache
   * immediately, unlike the prior KV-backed cache where the second
   * read could miss for up to 60s of edge-cache propagation.
   */
  CACHE_DO?: DurableObjectNamespace;
}

type StatsDOStub = {
  recordEvents(e: StatsEvent[], consumer: string | null): Promise<void>;
  getStats(): Promise<DailyStats>;
};

type CacheDOStub = {
  read(key: string): Promise<CachedResponse | null>;
  write(key: string, entry: CachedResponse, ttlSeconds: number): Promise<void>;
};

let circuitMissingWarned = false;

function statsStub(env: Env): StatsDOStub | null {
  return env.STATS_DO
    ? (env.STATS_DO.get(
        env.STATS_DO.idFromName("stats-singleton"),
      ) as unknown as StatsDOStub)
    : null;
}

function cacheStub(env: Env): CacheDOStub | null {
  return env.CACHE_DO
    ? (env.CACHE_DO.get(
        env.CACHE_DO.idFromName("cache-singleton"),
      ) as unknown as CacheDOStub)
    : null;
}

/**
 * Stats events accumulate over the lifetime of a request and are flushed
 * to the StatsDO via ctx.waitUntil so the write doesn't add latency to the
 * response path. The DO serializes increments through a single actor — no
 * read-modify-write races, no KV cache lag. The app label is worked out
 * once at request entry so every event lands in the same per-app bucket
 * even if the header is removed or rewritten mid-flow.
 */
function statsFlusher(
  env: Env,
  ctx: ExecutionContext,
  consumer: string,
  statsEvents: StatsEvent[],
): () => void {
  return () => {
    if (statsEvents.length === 0) return;
    const stub = statsStub(env);
    if (stub) {
      const batch = statsEvents.slice();
      ctx.waitUntil(stub.recordEvents(batch, consumer));
    }
    statsEvents.length = 0;
  };
}

/**
 * The /stats label for a request: the app it names in `x-fortune-consumer`,
 * else a guess from its other headers, marked `dev-` for the development
 * token so local runs and evals never count as the production app.
 */
function statsConsumer(request: Request, dev: boolean): string {
  const name =
    request.headers.get("x-fortune-consumer")?.trim() ||
    unlabelledConsumer(request.headers);
  return dev ? `dev-${name}`.slice(0, 32) : name;
}

/**
 * A /stats label for a request that names no app, taken from what it carries
 * anyway: Claude Code's user agent, the zone a calling Worker runs on
 * (Cloudflare's `cf-worker` header, so every app on one domain shares a
 * label), or the SDK's language. Most traffic once
 * landed in one "unknown" bucket, so nobody could see what spent the free
 * tiers (fortune-llm#53). The "unknown-" start marks it as a guess, and the
 * result keeps to the stats rule: at most 32 of a-z, 0-9, "-" and "_".
 */
export function unlabelledConsumer(headers: Headers): string {
  const agent = headers.get("user-agent") ?? "";
  const site = headers.get("cf-worker");
  const who = /^claude-cli\//i.test(agent)
    ? "claude-code"
    : site
      ? `worker-${site}`
      : (headers.get("x-stainless-lang") ?? agent.split(/[/\s]/)[0] ?? "");
  const slug = who
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return slug ? `unknown-${slug}`.slice(0, 32) : "unknown";
}

function warnIfCircuitMissing(env: Env): void {
  if (env.CIRCUIT || circuitMissingWarned) return;
  circuitMissingWarned = true;
  console.warn(
    "fortune-llm: CIRCUIT KV namespace not bound — circuit breaker disabled. " +
      "Run `wrangler kv namespace create CIRCUIT` and add the id to wrangler.toml.",
  );
}

// ── Route handlers ───────────────────────────────────────────────────────────

async function handleStats(request: Request, env: Env): Promise<Response> {
  const statsAuth = authenticate(
    request,
    env.GATEWAY_TOKEN,
    env.GATEWAY_DEV_TOKEN,
  );
  if (!statsAuth.ok) {
    return jsonError(
      statsAuth.status,
      "authentication_error",
      statsAuth.message,
    );
  }
  const stub = statsStub(env);
  if (!stub) {
    return new Response(
      JSON.stringify({ error: "STATS_DO binding not configured" }),
      {
        status: 503,
        headers: {
          "content-type": "application/json",
          "access-control-allow-origin": "*",
        },
      },
    );
  }
  // /stats reads from the DO so data is strongly consistent with all
  // prior recordEvents calls — no 60s KV edge-cache lag.
  const stats = await stub.getStats();
  const total = stats.totals.requests || 1;
  const cacheTotal =
    stats.totals.cache_hits + stats.totals.cache_misses || 1;
  return new Response(
    JSON.stringify({
      ...stats,
      derived: {
        cache_hit_rate: stats.totals.cache_hits / cacheTotal,
        error_rate: stats.totals.errors / total,
        rate_limited_rate: stats.totals.rate_limited / total,
      },
    }),
    {
      headers: {
        "content-type": "application/json",
        "access-control-allow-origin": "*",
      },
    },
  );
}

function handleHealthz(env: Env): Response {
  const geminiKeys = resolveGeminiKeys(
    env.GEMINI_API_KEYS,
    env.GEMINI_API_KEY,
  );
  const openRouterModels = resolveOpenRouterModels(
    env.DEFAULT_OPENROUTER_MODELS,
  );
  return new Response(
    JSON.stringify({
      ok: true,
      oss_model: env.DEFAULT_OSS_MODEL ?? "@cf/google/gemma-4-26b-a4b-it",
      gemini_model: env.DEFAULT_GEMINI_MODEL ?? DEFAULT_GEMINI_MODEL,
      gemini_fallback_models:
        env.GEMINI_FALLBACK_MODELS ?? DEFAULT_GEMINI_FALLBACK_MODELS,
      groq_model: env.DEFAULT_GROQ_MODEL ?? DEFAULT_GROQ_MODEL,
      cerebras_model: env.DEFAULT_CEREBRAS_MODEL ?? DEFAULT_CEREBRAS_MODEL,
      github_models_model:
        env.DEFAULT_GITHUB_MODELS_MODEL ?? DEFAULT_GITHUB_MODELS_MODEL,
      mistral_model: env.DEFAULT_MISTRAL_MODEL ?? DEFAULT_MISTRAL_MODEL,
      openrouter_models: openRouterModels,
      backends: {
        "workers-ai": true, // bound by the AI binding, always available
        gemini: geminiKeys.length > 0,
        // Omit gemini_key_count — the exact number of configured API keys
        // is operational detail that needn't be visible to unauthenticated
        // callers scanning the public /healthz probe.
        groq: Boolean(env.GROQ_API_KEY),
        cerebras: Boolean(env.CEREBRAS_API_KEY),
        "github-models": Boolean(env.GITHUB_MODELS_API_KEY),
        mistral: Boolean(env.MISTRAL_API_KEY),
        openrouter: Boolean(env.OPENROUTER_API_KEY),
        // Do not expose whether a paid Anthropic key is configured to
        // unauthenticated callers — its presence is a billing secret.
        // Operators can check wrangler secrets or authenticate to infer it.
      },
    }),
    {
      headers: {
        "content-type": "application/json",
        "access-control-allow-origin": "*",
      },
    },
  );
}

// ── Request pipeline helpers ─────────────────────────────────────────────────

// Rate limit scoped by `x-fortune-consumer` header (when set) or by IP.
// Per-consumer scoping prevents one runaway consumer from draining everyone
// else's quota. Per-consumer overrides via RATE_LIMIT_PER_MIN_<CONSUMER> env.
// Fails open if KV is unavailable. Returns a 429 Response on limit breach,
// null when the request is allowed through.
async function applyRateLimit(
  request: Request,
  env: Env,
  dev: boolean,
  statsEvents: StatsEvent[],
  flushStats: () => void,
): Promise<Response | null> {
  const globalRateLimit = resolveRateLimitPerMin(env.RATE_LIMIT_PER_MIN);
  if (globalRateLimit === 0) return null;
  const envBag = env as unknown as Record<string, string | undefined>;
  const { scope, kind } = getRateLimitScope(request, envBag, dev);
  const effectiveLimit =
    kind === "consumer"
      ? resolveConsumerRateLimit(scope, globalRateLimit, envBag)
      : globalRateLimit;
  const decision = await checkRateLimit(scope, effectiveLimit, env.CIRCUIT);
  if (decision.allowed) return null;
  statsEvents.push({ kind: "request" }, { kind: "rate_limited" });
  flushStats();
  return new Response(
    JSON.stringify({
      type: "error",
      error: {
        type: "rate_limit_error",
        message:
          `Rate limit exceeded: ${decision.count}/${decision.limit}` +
          ` req/min for ${kind}=${scope}.` +
          ` Retry in ${decision.retryAfterSeconds}s.`,
      },
    }),
    {
      status: 429,
      headers: {
        "content-type": "application/json",
        "access-control-allow-origin": "*",
        // Expose rate-limit diagnostic headers to cross-origin clients.
        "access-control-expose-headers": EXPOSE_HEADERS,
        "retry-after": String(decision.retryAfterSeconds),
        "x-fortune-llm-rate-limit": `${decision.count}/${decision.limit}`,
        "x-fortune-llm-rate-scope": `${kind}:${scope}`,
      },
    },
  );
}

// Reads and size-checks the request body. Returns `{ rawBody }` on success
// or a 413 Response on oversize. GET/HEAD callers get rawBody "".
async function readBody(
  request: Request,
): Promise<{ rawBody: string } | Response> {
  if (request.method === "GET" || request.method === "HEAD") {
    return { rawBody: "" };
  }
  const clRaw = request.headers.get("content-length");
  // Use Number() instead of parseInt() so scientific-notation values like
  // "1e7" are parsed to their full numeric value (parseInt("1e7") === 1,
  // defeating the fast-reject for any Content-Length expressed that way).
  const contentLength = clRaw !== null ? Number(clRaw) : NaN;
  if (Number.isFinite(contentLength) && contentLength > 1_048_576) {
    return jsonError(
      413,
      "request_too_large",
      "Request body exceeds 1 MB limit",
    );
  }
  const rawBody = await request.text();
  // Enforce the limit on the actual body size when Content-Length was absent
  // or non-numeric — a missing header must not be a bypass vector.
  // Use byteLength (not .length) so multi-byte UTF-8 characters don't
  // allow payloads larger than 1 MiB to slip through the character-count check.
  if (new TextEncoder().encode(rawBody).byteLength > 1_048_576) {
    return jsonError(
      413,
      "request_too_large",
      "Request body exceeds 1 MB limit",
    );
  }
  return { rawBody };
}

// Validates the /v1/messages request shape. Returns null when valid,
// or a 400 Response describing the first field violation.
function validateMessages(
  parsed: AnthropicMessagesRequest,
): Response | null {
  if (!parsed || !Array.isArray(parsed.messages)) {
    return jsonError(
      400,
      "invalid_request_error",
      "Field 'messages' must be an array.",
    );
  }
  if (parsed.messages.length === 0) {
    return jsonError(
      400,
      "invalid_request_error",
      "Field 'messages' must not be empty.",
    );
  }
  // Routing and every translator read `m.content` and `block.type`, so a
  // null entry would throw out of the handler instead of returning a 400.
  const isBlock = (b: unknown) => typeof b === "object" && b !== null;
  // Translators read an image block's `source` directly.
  const isContentBlock = (b: unknown) =>
    isBlock(b) &&
    ((b as { type?: unknown }).type !== "image" ||
      isBlock((b as { source?: unknown }).source));
  const badMessage = parsed.messages.some(
    (m) =>
      !isBlock(m) ||
      (typeof m.content !== "string" &&
        !(Array.isArray(m.content) && m.content.every(isContentBlock))),
  );
  const badSystem =
    Array.isArray(parsed.system) && !parsed.system.every(isBlock);
  if (badMessage || badSystem) {
    return jsonError(
      400,
      "invalid_request_error",
      "Each message needs string or array content of block objects.",
    );
  }
  // Every tool translator maps over `tools`, so a bad shape would fail each
  // tier and come back as a 503 instead of the caller's 400.
  if (
    parsed.tools !== undefined &&
    !(Array.isArray(parsed.tools) && parsed.tools.every(isBlock))
  ) {
    return jsonError(
      400,
      "invalid_request_error",
      "Field 'tools' must be an array of tool objects.",
    );
  }
  if (
    typeof parsed.max_tokens !== "number" ||
    !Number.isFinite(parsed.max_tokens) ||
    !Number.isInteger(parsed.max_tokens) ||
    parsed.max_tokens <= 0
  ) {
    return jsonError(
      400,
      "invalid_request_error",
      "Field 'max_tokens' must be a positive integer.",
    );
  }
  return null;
}

// ── Cache helpers ─────────────────────────────────────────────────────────────

// Reads the cache for `cacheKey` and, on a hit, returns a ready Response.
// Returns null on a cache miss or a malformed SSE entry (fall through to
// fresh dispatch). Does NOT push cache_miss on a miss — the dispatch loop
// does that when the upstream call completes, avoiding a double-count.
async function lookupAndServeCache(
  cacheKey: string,
  cacheStub: CacheDOStub | null,
  envCircuit: KVNamespace | undefined,
  wantsStream: boolean,
  statsEvents: StatsEvent[],
  flushStats: () => void,
): Promise<Response | null> {
  let cached = null;
  if (cacheStub) {
    try {
      cached = await cacheStub.read(cacheKey);
    } catch (err) {
      console.warn("fortune-llm: CACHE_DO read failed:", errorMessage(err));
    }
  } else {
    cached = await readCache(cacheKey, envCircuit);
  }
  if (!cached) return null;

  const cacheAge = Math.floor((Date.now() - cached.cachedAt) / 1000);
  const diagnosticHeaders: Record<string, string> = {
    "access-control-allow-origin": "*",
    "x-fortune-llm-route": cached.tier,
    "x-fortune-llm-model": cached.model,
    "x-fortune-llm-cache": wantsStream ? "hit-stream" : "hit",
    "x-fortune-llm-cache-age-s": String(cacheAge),
  };

  if (wantsStream) {
    // Reconstruct message + emit as Anthropic SSE.
    let msg;
    try {
      msg = JSON.parse(cached.body);
    } catch {
      msg = null;
    }
    if (msg && typeof msg === "object" && Array.isArray(msg.content)) {
      const sseResp = synthesizeAnthropicSSE(msg);
      const headers = new Headers(sseResp.headers);
      for (const [k, v] of Object.entries(diagnosticHeaders)) {
        headers.set(k, v);
      }
      statsEvents.push({ kind: "cache_hit" });
      flushStats();
      return new Response(sseResp.body, { status: 200, headers });
    }
    // Malformed cached entry — fall through to a fresh dispatch.
    return null;
  }

  statsEvents.push({ kind: "cache_hit" });
  flushStats();
  return new Response(cached.body, {
    status: 200,
    headers: {
      "content-type": "application/json",
      ...diagnosticHeaders,
    },
  });
}

// ── Chain dispatch ────────────────────────────────────────────────────────────

type ChainResult =
  | { ok: true; response: Response }
  | {
      ok: false;
      errors: Array<{ tier: BackendKind; error: string }>;
      skipped: Array<{ tier: BackendKind; until: number }>;
      answered: BackendKind[];
    };

// Iterates `chain.tiers`, skipping circuit-open backends and catching per-tier
// errors. On the first success, optionally caches the response body and
// synthesizes SSE if `wantsStream`. Returns `{ ok: true, response }` on the
// first successful tier, or `{ ok: false, errors, skipped, answered }`
// once all tiers are exhausted.
async function runChain(
  chain: RouteChain,
  env: Env,
  effectiveParsed: AnthropicMessagesRequest,
  request: Request,
  rawBody: string,
  cacheEligible: boolean,
  cacheKey: string | null,
  wantsStream: boolean,
  cacheStub: CacheDOStub | null,
  cacheTtl: number,
  tripDurationMs: number,
  statsEvents: StatsEvent[],
  flushStats: () => void,
): Promise<ChainResult> {
  const errors: Array<{ tier: BackendKind; error: string }> = [];
  const skipped: Array<{ tier: BackendKind; until: number }> = [];
  // Tiers whose provider answered: their quota is spent even when the reply
  // is then refused here (empty, off schema, a stream with no words).
  const answered: BackendKind[] = [];
  const clientTimeout = request.headers.get("x-stainless-timeout");
  const startedAt = Date.now();
  const deadline = startedAt + chainBudgetMs(env.CHAIN_TIME_LIMIT_MS, clientTimeout);
  const callerLeaves = callerDeadline(clientTimeout, startedAt);
  const longContext = estimateInputTokens(effectiveParsed) > LONG_CONTEXT_THRESHOLD;

  for (let i = 0; i < chain.tiers.length; i++) {
    const tier = chain.tiers[i];
    if (!tier) continue;

    const until = await circuitOpenUntil(tier, request, env);
    if (until !== undefined) {
      skipped.push({ tier, until });
      continue;
    }

    const left = deadline - Date.now();
    const notTried = whyNotTried(tier, left, callerLeaves);
    if (notTried) {
      errors.push({ tier, error: notTried });
      continue;
    }

    try {
      const resp = await invokeTimed(
        tier,
        left,
        longContext,
        env,
        effectiveParsed,
        request,
        rawBody,
        () => {
          if (!answered.includes(tier)) answered.push(tier);
        },
      );
      await rejectUnusableReply(tier, resp, effectiveParsed);
      const headers = routeHeaders(resp, tier, chain, errors, skipped, answered);
      const response = await tierResponse(resp, tier, headers, {
        env,
        effectiveParsed,
        cacheEligible,
        cacheKey,
        wantsStream,
        cacheStub,
        cacheTtl,
        statsEvents,
        flushStats,
      });
      return { ok: true, response };
    } catch (err) {
      const msg = errorMessage(err);
      console.error(`fortune-llm: tier ${tier} failed:`, msg);
      // Note: do NOT push to `skipped` here — this tier was actually tried
      // (it belongs in `errors`). `skipped` is reserved for tiers whose
      // circuit was already open at the top of this request loop.
      errors.push({ tier, error: msg });
      statsEvents.push({ kind: "tier_fail", tier });
      await tripOnQuota(tier, err, msg, request, effectiveParsed, env, tripDurationMs);
    }
  }

  return { ok: false, errors, skipped, answered };
}

/**
 * When a tier's circuit is open, the time it reopens. Anthropic is never
 * circuit-gated — it's opt-in and paid; if the user explicitly asked for
 * it, give it through regardless. A circuit trips only on the shared key's
 * failures (tripOnQuota), so a caller's own key still goes.
 */
async function circuitOpenUntil(
  tier: BackendKind,
  request: Request,
  env: Env,
): Promise<number | undefined> {
  if (tier === "anthropic" || usesCallerKey(request.headers, tier)) return undefined;
  const state: CircuitState = await getCircuitState(tier, env.CIRCUIT);
  return state.open && typeof state.until === "number" ? state.until : undefined;
}

/** Why a tier is not called at all for lack of time, if it is not. */
function whyNotTried(
  tier: BackendKind,
  left: number,
  callerLeaves: number | undefined,
): string | undefined {
  if (tier !== "anthropic") {
    return left <= 0 ? `${tier} not tried: time budget spent` : undefined;
  }
  return paidHasTime(callerLeaves, Date.now())
    ? undefined
    : "anthropic not tried: caller about to give up";
}

/** Throws when a tier's reply can't be handed on, so the chain moves on. */
async function rejectUnusableReply(
  tier: BackendKind,
  resp: Response,
  parsed: AnthropicMessagesRequest,
): Promise<void> {
  if (tier === "anthropic") {
    await rejectCappedPaid(resp);
    return;
  }
  await rejectEmptyReply(tier, resp);
  await rejectOffSchemaReply(tier, resp, parsed);
}

/**
 * The response for a tier that answered. Only 200 JSON replies are cached:
 * SSE replies (which only appear when caching was ineligible, i.e.
 * !cacheEligible) skip the store and stream through normally.
 */
async function tierResponse(
  resp: Response,
  tier: BackendKind,
  headers: Headers,
  opts: {
    env: Env;
    effectiveParsed: AnthropicMessagesRequest;
    cacheEligible: boolean;
    cacheKey: string | null;
    wantsStream: boolean;
    cacheStub: CacheDOStub | null;
    cacheTtl: number;
    statsEvents: StatsEvent[];
    flushStats: () => void;
  },
): Promise<Response> {
  const { env, effectiveParsed, cacheEligible, cacheKey, wantsStream } = opts;
  const { cacheStub, cacheTtl, statsEvents, flushStats } = opts;
  if (
    cacheEligible &&
    cacheKey &&
    resp.status === 200 &&
    (resp.headers.get("content-type") ?? "").includes("application/json")
  ) {
    const response = await storeAndRespond(resp, headers, tier, {
      env,
      cacheKey,
      wantsStream,
      cacheStub,
      cacheTtl,
      statsEvents,
    });
    flushStats();
    return response;
  }

  if (cacheEligible) {
    headers.set("x-fortune-llm-cache", "miss-skip");
    statsEvents.push({ kind: "cache_miss" });
  }
  statsEvents.push({ kind: "tier_ok", tier });
  flushStats();
  if (wantsStream && effectiveParsed.stream !== true && isJson200(resp)) {
    return streamWholeReply(resp, headers);
  }
  return new Response(resp.body, {
    status: resp.status,
    statusText: resp.statusText,
    headers,
  });
}

/**
 * One tier call under its time limit: the tier's own limit or what is left
 * of the chain budget, whichever is shorter. Paid Anthropic is the last
 * resort and runs without either.
 */
function invokeTimed(
  tier: BackendKind,
  left: number,
  longContext: boolean,
  env: Env,
  parsed: AnthropicMessagesRequest,
  request: Request,
  rawBody: string,
  onAnswer: () => void,
): Promise<Response> {
  if (tier === "anthropic") {
    // Anthropic's error replies come back as responses, not throws.
    return invokeTier(tier, env, parsed, request, rawBody).then((resp) => {
      if (resp.ok) onAnswer();
      return resp;
    });
  }
  const own = longContext
    ? undefined
    : tierLimitMs(
        tier,
        env as unknown as Record<string, unknown>,
        parsed.max_tokens,
      );
  const ms = own !== undefined && own < left ? own : left;
  const upstream = new AbortController();
  return withTimeLimit(
    async (signal) => {
      const both = AbortSignal.any([signal, upstream.signal]);
      onProviderAnswer(both, onAnswer);
      const resp = await invokeTier(tier, env, parsed, request, rawBody, both);
      if (!(resp.headers.get("content-type") ?? "").includes("text/event-stream")) {
        return resp;
      }
      // Held until its first words, so a stream that fails before then
      // falls through to the next tier like any failed call.
      return holdUntilFirstWords(resp, tier, {
        idleMs: streamIdleMs(env as unknown as Record<string, unknown>),
        signal,
        stopUpstream: () => upstream.abort(),
      });
    },
    ms,
    () => new TierTimeoutError(tier, ms),
  );
}

// Copies the tier's headers and adds the gateway's routing diagnostics.
function routeHeaders(
  resp: Response,
  tier: BackendKind,
  chain: RouteChain,
  errors: Array<{ tier: BackendKind; error: string }>,
  skipped: Array<{ tier: BackendKind; until: number }>,
  answered: BackendKind[],
): Headers {
  const headers = new Headers(resp.headers);
  if (answered.length > 0) headers.set(ANSWERED_HEADER, answered.join(","));
  headers.set("x-fortune-llm-route", tier);
  headers.set("x-fortune-llm-chain", chain.tiers.join(","));
  headers.set("x-fortune-llm-reason", chain.reason);
  if (errors.length > 0) {
    headers.set("x-fortune-llm-prior-errors", formatPriorErrorsHeader(errors));
  }
  if (skipped.length > 0) {
    headers.set("x-fortune-llm-skipped", formatSkippedHeader(skipped));
  }
  headers.set("access-control-allow-origin", "*");
  headers.set("access-control-expose-headers", EXPOSE_HEADERS);
  return headers;
}

// Cache write: reads the body so it can be both stored and returned, as
// JSON or (for stream requests) as SSE synthesized from that JSON.
async function storeAndRespond(
  resp: Response,
  headers: Headers,
  tier: BackendKind,
  opts: {
    env: Env;
    cacheKey: string;
    wantsStream: boolean;
    cacheStub: CacheDOStub | null;
    cacheTtl: number;
    statsEvents: StatsEvent[];
  },
): Promise<Response> {
  const { env, cacheKey, wantsStream, cacheStub, cacheTtl, statsEvents } = opts;
  const bodyText = await resp.text();
  const modelLabel = headers.get("x-fortune-llm-model") ?? tier;
  // For stream requests: parse before caching so we never persist a
  // non-JSON body. A parse failure returns 502 without touching cache,
  // letting the next identical request try a fresh upstream call.
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let streamMsg: any = undefined;
  if (wantsStream) {
    try {
      streamMsg = JSON.parse(bodyText);
    } catch {
      statsEvents.push({ kind: "error" });
      const failed = jsonError(
        502,
        "upstream_error",
        `${tier} returned non-JSON body; cannot synthesize SSE stream`,
      );
      const named = headers.get(ANSWERED_HEADER);
      if (named) failed.headers.set(ANSWERED_HEADER, named);
      return failed;
    }
  }
  const cacheEntry = {
    body: bodyText,
    tier,
    model: modelLabel,
    cachedAt: Date.now(),
  };
  if (cacheStub) {
    try {
      await cacheStub.write(cacheKey, cacheEntry, cacheTtl);
    } catch (err) {
      console.warn("fortune-llm: CACHE_DO write failed:", errorMessage(err));
    }
  } else {
    await writeCache(cacheKey, cacheEntry, cacheTtl, env.CIRCUIT);
  }
  if (wantsStream) {
    const sseResp = synthesizeAnthropicSSE(streamMsg);
    const sseHeaders = new Headers(sseResp.headers);
    headers.forEach((v, k) => sseHeaders.set(k, v));
    sseHeaders.set("content-type", "text/event-stream; charset=utf-8");
    sseHeaders.set("x-fortune-llm-cache", "miss-stored-stream");
    statsEvents.push({ kind: "cache_miss" }, { kind: "tier_ok", tier });
    return new Response(sseResp.body, { status: 200, headers: sseHeaders });
  }
  headers.set("x-fortune-llm-cache", "miss-stored");
  statsEvents.push({ kind: "cache_miss" }, { kind: "tier_ok", tier });
  return new Response(bodyText, {
    status: 200,
    statusText: resp.statusText,
    headers,
  });
}

// Trips the circuit on quota / rate-limit signals so subsequent requests
// skip this tier outright instead of repeatedly burning a fetch on a
// guaranteed failure.
async function tripOnQuota(
  tier: BackendKind,
  err: unknown,
  msg: string,
  request: Request,
  parsed: AnthropicMessagesRequest,
  env: Env,
  tripDurationMs: number,
): Promise<void> {
  if (tier === "anthropic") return;
  // A BYOK request exhausting the caller's own donated key must not
  // disable this tier for all other users on the shared gateway pool.
  if (usesCallerKey(request.headers, tier)) return;
  // Nor may one Gemini model a caller pinned by name: the others still answer.
  const geminiDefault = env.DEFAULT_GEMINI_MODEL ?? DEFAULT_GEMINI_MODEL;
  if (tier === "gemini" && pinnedGeminiModel(geminiDefault, env.GEMINI_FALLBACK_MODELS, parsed.model)) return;
  // A timeout belongs to this one request (time-limit.ts), never the tier.
  const ms = err instanceof TierTimeoutError ? 0 : tripMsFor(err, tripDurationMs);
  if (ms > 0) await tripCircuit(tier, env.CIRCUIT, ms, msg);
}

/**
 * Paid Anthropic answers 400 invalid_request_error "You have reached your
 * specified API usage limits. You will regain access on 2026-12-01 at 00:00
 * UTC." when its spend cap is hit. Passed on, apps read that as their own
 * bad request; as a failed tier it ends in the gateway's typed busy answer.
 */
async function rejectCappedPaid(resp: Response): Promise<void> {
  if (resp.status !== 400) return;
  let message = "";
  try {
    const body = (await resp.clone().json()) as { error?: { message?: string } };
    message = body.error?.message ?? "";
  } catch {
    return;
  }
  if (!/usage limits?/i.test(message)) return;
  const until = /regain access on (\d{4}-\d{2}-\d{2}) at (\d{2}:\d{2}) UTC/i.exec(
    message,
  );
  const when = until ? `${until[1]}T${until[2]}:00Z` : "unknown";
  throw new Error(`Anthropic 400 capped until ${when}`);
}

/** Shown to people by apps: plain, and true whatever the tiers say. */
const BUSY_MESSAGE =
  "Every free model is busy or out right now. Try again in a few minutes.";
/**
 * The tiers whose provider answered this request, comma-separated, on every
 * response the chain makes. A caller that budgets per tier keeps a tier
 * counted when it is named here, even on a 503: its quota was spent.
 */
const ANSWERED_HEADER = "x-fortune-llm-answered";

/** Shortest wait suggested in retry-after, in seconds. */
const MIN_RETRY_AFTER_S = 60;

// Builds the final 503 response after all chain tiers are exhausted. The
// error types stay as before (local-routines match them, and read the
// "open until <ISO>" times in `detail`); the message is plain, retry-after
// says when the first tier reopens, and x-should-retry stops the SDKs
// retrying a chain that just failed end to end.
function chainExhaustedResponse(
  errors: Array<{ tier: BackendKind; error: string }>,
  skipped: Array<{ tier: BackendKind; until: number }>,
  answered: BackendKind[],
  chain: RouteChain,
  statsEvents: StatsEvent[],
  flushStats: () => void,
): Response {
  statsEvents.push({ kind: "error" });
  flushStats();
  const soonest = Math.min(...skipped.map((s) => s.until));
  const retryAfterS = Number.isFinite(soonest)
    ? Math.max(MIN_RETRY_AFTER_S, Math.ceil((soonest - Date.now()) / 1000))
    : MIN_RETRY_AFTER_S;
  const headers: Record<string, string> = {
    "content-type": "application/json",
    "access-control-allow-origin": "*",
    "access-control-expose-headers": EXPOSE_HEADERS,
    "retry-after": String(retryAfterS),
    "x-should-retry": "false",
  };
  if (skipped.length > 0) {
    headers["x-fortune-llm-skipped"] = formatSkippedHeader(skipped);
  }
  if (answered.length > 0) headers[ANSWERED_HEADER] = answered.join(",");
  const capped = errors
    .map((e) => /capped until (\S+)/.exec(e.error)?.[1])
    .find((d) => d !== undefined);
  const detail = [
    ...skipped.map(
      (s) => `${s.tier} (open until ${new Date(s.until).toISOString()})`,
    ),
    ...errors.map((e) => `${e.tier} (${errorLabel(e.error)})`),
  ].join(", ");
  return new Response(
    JSON.stringify({
      type: "error",
      error: {
        type: skipped.length > 0 ? "quota_exhausted" : "all_backends_failed",
        message: BUSY_MESSAGE,
        detail:
          `all backends unavailable in chain [${chain.tiers.join(",")}]: ` +
          detail,
        retry_after_s: retryAfterS,
        ...(capped ? { paid_capped_until: capped } : {}),
      },
    }),
    { status: 503, headers },
  );
}

/**
 * The Anthropic endpoints besides /v1/messages that the gateway forwards,
 * in the exact spellings Anthropic serves. Anything else under /v1/ is a
 * 404, so no other spelling of /v1/messages (`/v1/m%65ssages`,
 * `/v1/MESSAGES`) can skip the free chain and reach paid Anthropic
 * (fortune-llm#61). No app called any other endpoint through the gateway
 * when this list was written (2026-11-25).
 */
const ANTHROPIC_ONLY_PATHS: readonly RegExp[] = [
  /^\/v1\/messages\/count_tokens$/,
  /^\/v1\/messages\/batches(\/[A-Za-z0-9_-]+(\/(results|cancel))?)?$/,
  /^\/v1\/models(\/[A-Za-z0-9._-]+)?$/,
];

/**
 * Non-messages endpoints (count_tokens, batches, etc.) are Anthropic-
 * specific and don't translate cleanly. Only forward when Anthropic is
 * configured; otherwise reject so callers see the policy clearly.
 */
async function handleAnthropicOnly(
  request: Request,
  url: URL,
  rawBody: string,
  dev: boolean,
  env: Env,
): Promise<Response> {
  if (!ANTHROPIC_ONLY_PATHS.some((p) => p.test(url.pathname))) {
    return jsonError(
      404,
      "not_found",
      `No route for ${request.method} ${url.pathname}`,
    );
  }
  if (dev) return devTokenPaidRefusal();
  if (!env.ANTHROPIC_API_KEY) {
    return jsonError(
      501,
      "not_implemented",
      `Endpoint ${url.pathname} is Anthropic-only and ANTHROPIC_API_KEY` +
        ` is not configured. Free backends only support /v1/messages.`,
    );
  }
  // scrubForAnthropic caps max_tokens only in a body it can read, so one
  // it can't (NaN, a stray comma) is refused here, as /v1/messages does.
  if (rawBody && !readsAsJson(rawBody)) {
    return jsonError(400, "invalid_request_error", "Body must be valid JSON.");
  }
  try {
    return withCors(
      await forwardToAnthropic(request, rawBody, env.ANTHROPIC_API_KEY),
    );
  } catch (err) {
    console.error("fortune-llm: Anthropic upstream failed:", errorMessage(err));
    return jsonError(
      502,
      "upstream_error",
      "Anthropic upstream failed. Please try again.",
    );
  }
}

function readsAsJson(body: string): boolean {
  try {
    JSON.parse(body);
    return true;
  } catch {
    return false;
  }
}

function parseMessagesBody(
  rawBody: string,
): AnthropicMessagesRequest | Response {
  let parsed: AnthropicMessagesRequest;
  try {
    parsed = JSON.parse(rawBody) as AnthropicMessagesRequest;
  } catch {
    return jsonError(
      400,
      "invalid_request_error",
      "Body must be valid JSON.",
    );
  }
  const invalid = validateMessages(parsed);
  if (invalid) return invalid;
  parsed.max_tokens = Math.min(parsed.max_tokens, MAX_OUTPUT_TOKENS);
  return parsed;
}

/**
 * The request with its path in one spelling: repeated slashes collapsed
 * and a trailing one dropped. Routing matches exact paths, so before this
 * `/v1/messages/` missed the free chain and went to paid Anthropic as an
 * Anthropic-only endpoint, even with fortune_route "free" (fortune-llm#61).
 * The rebuilt request carries the new URL to forwardToAnthropic too.
 */
function withCanonicalPath(request: Request): Request {
  const url = new URL(request.url);
  const path = url.pathname.replace(/\/{2,}/g, "/").replace(/(.)\/$/, "$1");
  if (path === url.pathname) return request;
  url.pathname = path;
  return new Request(url.toString(), request);
}

/** Routes served before /v1/ auth: stats, health, preflight and 404. */
function routeOutsideApi(
  request: Request,
  url: URL,
  env: Env,
): Promise<Response> | Response | null {
  // GET /stats — auth-protected observability (strongly consistent via DO).
  if (request.method === "GET" && url.pathname === "/stats") {
    return handleStats(request, env);
  }

  if (request.method === "GET" && url.pathname === "/healthz") {
    return handleHealthz(env);
  }

  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: corsHeaders() });
  }

  if (!url.pathname.startsWith("/v1/")) {
    return jsonError(
      404,
      "not_found",
      `No route for ${request.method} ${url.pathname}`,
    );
  }
  return null;
}

// ── Main handler ─────────────────────────────────────────────────────────────

export default {
  async fetch(
    request: Request,
    env: Env,
    ctx: ExecutionContext,
  ): Promise<Response> {
    request = withCanonicalPath(request);
    const url = new URL(request.url);
    const nonApi = routeOutsideApi(request, url, env);
    if (nonApi) return nonApi;

    const auth = authenticate(request, env.GATEWAY_TOKEN, env.GATEWAY_DEV_TOKEN);
    if (!auth.ok) {
      return jsonError(auth.status, "authentication_error", auth.message);
    }

    const statsEvents: StatsEvent[] = [];
    const flushStats = statsFlusher(
      env,
      ctx,
      statsConsumer(request, auth.dev),
      statsEvents,
    );
    const rateLimitResp = await applyRateLimit(
      request,
      env,
      auth.dev,
      statsEvents,
      flushStats,
    );
    if (rateLimitResp) return rateLimitResp;

    const bodyResult = await readBody(request);
    if (bodyResult instanceof Response) return bodyResult;
    const { rawBody } = bodyResult;

    if (!(request.method === "POST" && url.pathname === "/v1/messages")) {
      return handleAnthropicOnly(request, url, rawBody, auth.dev, env);
    }

    const parsed = parseMessagesBody(rawBody);
    if (parsed instanceof Response) return parsed;
    const route = (parsed.metadata as { fortune_route?: string } | undefined)
      ?.fortune_route;
    if (auth.dev && route === "anthropic") return devTokenPaidRefusal();

    // Past validation — this is a real /v1/messages request.
    statsEvents.push({ kind: "request" });

    // Cache lookup: a hit short-circuits the entire chain. Saves the
    // full provider round-trip — biggest single quota multiplier on
    // top of the multi-provider chain itself.
    //
    // Streaming variant: cached entries are always stored as JSON
    // (Anthropic message shape). When the consumer asked for `stream: true`,
    // we synthesize SSE from the cached JSON via sse.ts. This way one cache
    // entry serves both stream and non-stream callers for the same prompt.
    const wantsStream = parsed.stream === true;
    const cacheTtl = resolveCacheTtlSeconds(env.CACHE_TTL_SECONDS);
    const cacheEligible = cacheTtl > 0 && isCacheable(parsed);
    // Cache lives in a DO actor — reads/writes are strongly consistent
    // so rapid-fire identical requests hit cache immediately. Fall back to
    // KV cache when CACHE_DO isn't present (local dev without the migration).
    const cacheDo = cacheStub(env);
    let cacheKey: string | null = null;
    if (cacheEligible) {
      cacheKey = await computeCacheKey(parsed);
      const hit = await lookupAndServeCache(
        cacheKey,
        cacheDo,
        env.CIRCUIT,
        wantsStream,
        statsEvents,
        flushStats,
      );
      if (hit) return hit;
    }

    // Streaming + cacheable + cache miss: force the upstream call to
    // non-streaming so we can buffer the full JSON, cache it, AND
    // synthesize SSE back to the consumer. This is the entire reason
    // stream-from-cache works — by canonicalizing on non-stream upstream,
    // one cache entry serves both stream and non-stream callers indefinitely.
    // A structured stream is read whole too, so its reply can be checked
    // against the schema (rejectOffSchemaReply) before any of it is sent.
    const structured = extractOutputSchema(parsed) !== null;
    const readWhole = wantsStream && (cacheEligible || structured);
    const effectiveParsed: AnthropicMessagesRequest = readWhole
      ? { ...parsed, stream: false }
      : parsed;

    const chain: RouteChain = decideRoute(parsed, {
      anthropicFallback: !auth.dev && Boolean(env.ANTHROPIC_API_KEY),
      privateConsumer: isPrivateConsumer(request, env.PRIVATE_CONSUMERS),
    });

    warnIfCircuitMissing(env);
    const tripDurationMs = resolveTripDurationMs(env.CIRCUIT_TRIP_DURATION_MS);

    const result = await runChain(
      chain,
      env,
      effectiveParsed,
      request,
      rawBody,
      cacheEligible,
      cacheKey,
      wantsStream,
      cacheDo,
      cacheTtl,
      tripDurationMs,
      statsEvents,
      flushStats,
    );
    if (result.ok) return result.response;
    return chainExhaustedResponse(
      result.errors,
      result.skipped,
      result.answered,
      chain,
      statsEvents,
      flushStats,
    );
  },
};

// ── Tier dispatcher ───────────────────────────────────────────────────────────

/**
 * Tiers that take one API key and one model and speak the OpenAI-compatible
 * wire format. Each entry names the env key (also used in the "not
 * configured" error) and how to pick the model.
 */
const SINGLE_MODEL_TIERS = {
  groq: {
    keyName: "GROQ_API_KEY",
    model: (env: Env) => env.DEFAULT_GROQ_MODEL ?? DEFAULT_GROQ_MODEL,
    call: callGroq,
  },
  cerebras: {
    keyName: "CEREBRAS_API_KEY",
    model: (env: Env) => env.DEFAULT_CEREBRAS_MODEL ?? DEFAULT_CEREBRAS_MODEL,
    call: callCerebras,
  },
  "github-models": {
    keyName: "GITHUB_MODELS_API_KEY",
    model: (env: Env) =>
      env.DEFAULT_GITHUB_MODELS_MODEL ?? DEFAULT_GITHUB_MODELS_MODEL,
    call: callGitHubModels,
  },
  mistral: {
    keyName: "MISTRAL_API_KEY",
    model: (env: Env) => env.DEFAULT_MISTRAL_MODEL ?? DEFAULT_MISTRAL_MODEL,
    call: callMistral,
  },
} as const satisfies Partial<
  Record<
    BackendKind & ByokProvider,
    {
      keyName: keyof Env;
      model: (env: Env) => string;
      call: (
        opts: { apiKey: string; model: string; signal?: AbortSignal },
        req: AnthropicMessagesRequest,
      ) => Promise<Response>;
    }
  >
>;

function isSingleModelTier(
  tier: BackendKind,
): tier is keyof typeof SINGLE_MODEL_TIERS {
  return Object.hasOwn(SINGLE_MODEL_TIERS, tier);
}

/**
 * Copy a backend response with the gateway's per-tier diagnostic headers
 * added. A key the caller supplied (BYOK) is flagged so they can tell
 * their own quota was used.
 */
function withTierHeaders(
  resp: Response,
  extra: Record<string, string>,
  keySource?: "byok" | "shared",
): Response {
  const headers = new Headers(resp.headers);
  for (const [name, value] of Object.entries(extra)) headers.set(name, value);
  if (keySource === "byok") headers.set("x-fortune-llm-byok", "true");
  return new Response(resp.body, {
    status: resp.status,
    statusText: resp.statusText,
    headers,
  });
}

function isJson200(resp: Response): boolean {
  const type = resp.headers.get("content-type") ?? "";
  return resp.status === 200 && type.includes("application/json");
}

/** Streams back a reply that was read whole for checking. */
async function streamWholeReply(
  resp: Response,
  headers: Headers,
): Promise<Response> {
  const message = (await resp.json()) as AnthropicMessageResponse;
  const sse = synthesizeAnthropicSSE(message);
  const sseHeaders = new Headers(sse.headers);
  headers.forEach((v, k) => sseHeaders.set(k, v));
  sseHeaders.set("content-type", "text/event-stream; charset=utf-8");
  return new Response(sse.body, { status: 200, headers: sseHeaders });
}

/**
 * A free model sometimes answers with no text and no tool call. Passed on,
 * that blank reply is cached and, once stored as chat history, makes the
 * Anthropic API reject every later turn. Throwing here moves the chain to
 * the next tier, as the tool-silence check in callWorkersAi does. A blank
 * stream is caught earlier, by holdUntilFirstWords (stream-gate.ts).
 */
async function rejectEmptyReply(tier: BackendKind, resp: Response): Promise<void> {
  const type = resp.headers.get("content-type") ?? "";
  if (resp.status !== 200 || !type.includes("application/json")) return;
  let msg: AnthropicMessageResponse;
  try {
    msg = (await resp.clone().json()) as AnthropicMessageResponse;
  } catch {
    return;
  }
  if (!saysSomething(msg)) throw new Error(`${tier} returned an empty reply`);
}

/**
 * A structured request (`output_config` json_schema) is answered by a JSON
 * object in every text block, which the SDK's `messages.parse` parses and
 * checks (a reply with only a tool call has no text to check). A free model that returns something else (prose, cut-off JSON,
 * an enum value outside the list) would fail there after the whole wait, so
 * throwing here moves the chain to the next tier instead. Streams are left
 * alone, as in rejectEmptyReply.
 */
async function rejectOffSchemaReply(
  tier: BackendKind,
  resp: Response,
  req: AnthropicMessagesRequest,
): Promise<void> {
  const format = extractOutputSchema(req);
  const type = resp.headers.get("content-type") ?? "";
  if (!format || resp.status !== 200 || !type.includes("application/json")) return;
  let msg: AnthropicMessageResponse;
  try {
    msg = (await resp.clone().json()) as AnthropicMessageResponse;
  } catch {
    return;
  }
  const texts = (Array.isArray(msg.content) ? msg.content : []).flatMap((b) =>
    b.type === "text" ? [b.text] : [],
  );
  // No text block (a tool call only) leaves the SDK's parsed_output null
  // without an error, so only text the SDK will parse is checked.
  const problem = firstSchemaProblem(texts, format.schema);
  if (problem) {
    throw new RequestShapeError(
      `${tier} reply off schema: ${problem} (stop_reason ${msg.stop_reason})`,
    );
  }
}

function firstSchemaProblem(
  texts: string[],
  schema: Record<string, unknown>,
): string | null {
  for (const text of texts) {
    let value: unknown;
    try {
      value = JSON.parse(unfenced(text));
    } catch {
      return "it is not JSON";
    }
    const miss = schemaMismatch(value, schema);
    if (miss) return miss;
  }
  return null;
}

/**
 * JSON wrapped in a Markdown code fence. Apps that read the reply leniently
 * (Knox strips fences) accept it, so it is checked rather than refused.
 */
function unfenced(text: string): string {
  const m = /^\s*```(?:json)?\s*\n([\s\S]*?)\n?```\s*$/.exec(text);
  return m ? (m[1] as string) : text;
}

async function invokeTier(
  tier: BackendKind,
  env: Env,
  parsed: AnthropicMessagesRequest,
  request: Request,
  rawBody: string,
  signal?: AbortSignal,
): Promise<Response> {
  if (tier === "workers-ai") {
    const model = env.DEFAULT_OSS_MODEL ?? "@cf/google/gemma-4-26b-a4b-it";
    const resp = await callWorkersAi(env.AI, model, parsed, signal);
    return withTierHeaders(resp, { "x-fortune-llm-model": model });
  }
  // BYOK: every non-workers-ai tier supports per-request key override via
  // x-fortune-byok-<provider>: <key>. Header wins; shared env key is the
  // fallback. `null` → tier not configured (handler throws and dispatcher
  // advances to the next tier).
  const resolveKey = (provider: ByokProvider, shared: string | undefined) =>
    resolveProviderKey(provider, shared, request.headers);

  if (tier === "gemini") {
    const byok = resolveKey("gemini", undefined);
    const keys = byok
      ? [byok.key]
      : resolveGeminiKeys(env.GEMINI_API_KEYS, env.GEMINI_API_KEY);
    if (keys.length === 0) {
      throw new Error("GEMINI_API_KEY not configured");
    }
    const models = resolveGeminiModels(
      env.DEFAULT_GEMINI_MODEL ?? DEFAULT_GEMINI_MODEL,
      env.GEMINI_FALLBACK_MODELS,
      parsed.model,
    );
    const { resp, model } = await callGeminiModels(
      keys,
      models,
      parsed,
      isKeyError,
      signal,
    );
    return withTierHeaders(
      resp,
      {
        "x-fortune-llm-model": model,
        ...(keys.length > 1
          ? { "x-fortune-llm-gemini-keys": String(keys.length) }
          : {}),
      },
      byok?.source,
    );
  }
  if (isSingleModelTier(tier)) {
    const spec = SINGLE_MODEL_TIERS[tier];
    const resolved = resolveKey(tier, env[spec.keyName]);
    if (!resolved) throw new Error(`${spec.keyName} not configured`);
    const model = spec.model(env);
    const resp = await spec.call({ apiKey: resolved.key, model, signal }, parsed);
    return withTierHeaders(
      resp,
      { "x-fortune-llm-model": model },
      resolved.source,
    );
  }
  if (tier === "openrouter") {
    const resolved = resolveKey("openrouter", env.OPENROUTER_API_KEY);
    if (!resolved) throw new Error("OPENROUTER_API_KEY not configured");
    const models = resolveOpenRouterModels(env.DEFAULT_OPENROUTER_MODELS);
    const resp = await callOpenRouter(
      { apiKey: resolved.key, models, signal },
      parsed,
    );
    return withTierHeaders(
      resp,
      {
        "x-fortune-llm-model": models[0] ?? "unknown",
        "x-fortune-llm-openrouter-models": String(models.length),
      },
      resolved.source,
    );
  }
  // tier === "anthropic" — paid escape valve. Auto-appended when ANTHROPIC_API_KEY
  // is configured (free chain failed → paid), or reached via explicit metadata
  // override. BYOK applies here too — a consumer can pass their own Anthropic
  // key to offload billing.
  const anth = resolveKey("anthropic", env.ANTHROPIC_API_KEY);
  if (!anth) throw new Error("ANTHROPIC_API_KEY not configured");
  const resp = await forwardToAnthropic(request, rawBody, anth.key);
  return anth.source === "byok" ? withTierHeaders(resp, {}, "byok") : resp;
}

// ── Utilities ─────────────────────────────────────────────────────────────────

// Diagnostic response headers exposed to cross-origin clients.
const EXPOSE_HEADERS =
  "x-fortune-llm-route, x-fortune-llm-chain, x-fortune-llm-reason, " +
  "x-fortune-llm-prior-errors, x-fortune-llm-skipped, x-fortune-llm-model, " +
  "x-fortune-llm-gemini-keys, x-fortune-llm-openrouter-models, " +
  "x-fortune-llm-cache, x-fortune-llm-cache-age-s, x-fortune-llm-rate-limit, " +
  "x-fortune-llm-rate-scope, x-fortune-llm-byok, " + ANSWERED_HEADER;

/**
 * Names each failed tier with only the leading `<Label> <status>` part of its
 * error (the text before the first colon). The rest is the raw upstream body,
 * which can carry account details, so it stays in `console.error`.
 * Control characters, and non-ASCII ones (a caller's field name
 * in a schema error), make `Headers.set` throw, which would discard the
 * successful tier's response, so collapse them to spaces.
 */
function formatPriorErrorsHeader(
  errors: Array<{ tier: BackendKind; error: string }>,
): string {
  return errors
    .map((e) => `${e.tier}:${errorLabel(e.error)}`)
    .join(" | ")
    .replace(/[^\x20-\x7e]+/g, " ");
}

/** The leading `<Label> <status>` part of a tier error, never the raw body. */
function errorLabel(error: string): string {
  return (error.split(":")[0] ?? "").slice(0, 80);
}

function formatSkippedHeader(
  skipped: Array<{ tier: BackendKind; until: number }>,
): string {
  return skipped
    .map((s) => `${s.tier}:${new Date(s.until).toISOString()}`)
    .join(",");
}

/**
 * A caller listed in PRIVATE_CONSUMERS. The header is not proof of who is
 * calling, but claiming a name only makes the claimant's own routing more
 * private, so nothing is gained by spoofing it.
 */
function isPrivateConsumer(request: Request, list: string | undefined): boolean {
  const name = request.headers.get("x-fortune-consumer")?.trim().toLowerCase();
  if (!name || !list) return false;
  return list
    .split(",")
    .map((n) => n.trim().toLowerCase())
    .includes(name);
}

/** The development token is for free-tier runs only; paid Anthropic needs the main token. */
function devTokenPaidRefusal(): Response {
  return jsonError(
    403,
    "permission_error",
    "The development token can't reach paid Anthropic. Use the free route.",
  );
}

function jsonError(status: number, type: string, message: string): Response {
  return new Response(
    JSON.stringify({ type: "error", error: { type, message } }),
    {
      status,
      headers: {
        "content-type": "application/json",
        "access-control-allow-origin": "*",
        "access-control-expose-headers": EXPOSE_HEADERS,
      },
    },
  );
}

function withCors(resp: Response): Response {
  const headers = new Headers(resp.headers);
  headers.set("access-control-allow-origin", "*");
  headers.set("access-control-expose-headers", EXPOSE_HEADERS);
  return new Response(resp.body, {
    status: resp.status,
    statusText: resp.statusText,
    headers,
  });
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function corsHeaders(): HeadersInit {
  return {
    "access-control-allow-origin": "*",
    "access-control-allow-methods": "GET, POST, OPTIONS",
    // Include all custom request headers that cross-origin clients send so
    // the preflight passes. Without x-fortune-consumer the browser blocks the
    // per-consumer rate-limit header; without x-fortune-byok-* BYOK calls
    // from browser apps always fail the preflight and never reach the Worker.
    "access-control-allow-headers":
      "x-api-key, anthropic-version, anthropic-beta, content-type, " +
      "authorization, x-fortune-consumer, x-fortune-byok-anthropic, " +
      "x-fortune-byok-groq, x-fortune-byok-cerebras, x-fortune-byok-gemini, " +
      "x-fortune-byok-openrouter, x-fortune-byok-github-models, " +
      "x-fortune-byok-mistral",
    "access-control-max-age": "86400",
    // Expose the diagnostic headers so cross-origin clients can read them.
    "access-control-expose-headers": EXPOSE_HEADERS,
  };
}
