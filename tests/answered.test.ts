import { afterEach, describe, expect, it, vi } from "vitest";
vi.mock("cloudflare:workers", () => ({ DurableObject: class {} }));

import worker from "../src/index.js";

// x-fortune-llm-answered names a tier the moment its provider's 2xx arrives,
// so a reply refused after that, anywhere, still counts (tellar#634).

const ctx = { waitUntil() {}, passThroughOnException() {} };
const subtle = crypto.subtle as unknown as Record<string, unknown>;
subtle.timingSafeEqual ??= (a: Uint8Array, b: Uint8Array) =>
  a.length === b.length && a.every((v, i) => v === b[i]);

const tools = [
  { name: "t", description: "d", input_schema: { type: "object", properties: {} } },
];
const env = {
  GATEWAY_TOKEN: "gateway-token",
  GROQ_API_KEY: "gsk_test",
  GEMINI_API_KEY: "AIza_test",
  CACHE_TTL_SECONDS: "0",
  RATE_LIMIT_PER_MIN: "0",
  TIER_TIME_LIMIT_MS_GROQ: "200",
  AI: { run: async () => ({ response: "" }) },
};

function pinned(route: string, extra: Record<string, unknown> = {}): Request {
  return new Request("https://gw.test/v1/messages", {
    method: "POST",
    headers: { "x-api-key": "gateway-token", "content-type": "application/json" },
    body: JSON.stringify({
      model: "claude-sonnet-5-5",
      max_tokens: 64,
      messages: [{ role: "user", content: "hi" }],
      metadata: { fortune_route: route },
      ...extra,
    }),
  });
}

/** A 200 whose body arrives after Groq's 200 ms limit (fake timers). */
function slowBody(): Response {
  const body = new ReadableStream({
    async start(c) {
      await new Promise((r) => setTimeout(r, 600));
      c.enqueue(new TextEncoder().encode("{}"));
      c.close();
    },
  });
  return new Response(body, { headers: { "content-type": "application/json" } });
}

const cases: Array<[string, string, () => Response, Record<string, unknown>]> = [
  [
    "Gemini blocks the prompt",
    "gemini",
    () => Response.json({ promptFeedback: { blockReason: "SAFETY" } }),
    {},
  ],
  [
    "Groq puts an error in a 200",
    "groq",
    () => Response.json({ error: { message: "x" } }),
    {},
  ],
  [
    "Workers AI answers nothing to tools",
    "workers-ai",
    () => Response.json({}),
    { tools },
  ],
];

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("a tier whose provider answered, then failed here", () => {
  it.each(cases)("is named: %s", async (_name, route, reply, extra) => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.stubGlobal("fetch", vi.fn(async () => reply()));

    const req = pinned(route, extra);

    const resp = await worker.fetch(req, env as never, ctx as never);

    expect([resp.status, resp.headers.get("x-fortune-llm-answered")]).toEqual([
      503,
      route,
    ]);
  });
});

it("names a tier whose body outlasts the time limit", async () => {
  vi.useFakeTimers();
  vi.spyOn(console, "error").mockImplementation(() => {});
  vi.stubGlobal("fetch", vi.fn(async () => slowBody()));

  const pending = worker.fetch(pinned("groq"), env as never, ctx as never);
  await vi.advanceTimersByTimeAsync(600);
  const resp = await pending;

  expect([resp.status, resp.headers.get("x-fortune-llm-answered")]).toEqual([
    503,
    "groq",
  ]);
});

describe("paid Anthropic, whose errors come back as responses", () => {
  const paid = { ...env, ANTHROPIC_API_KEY: "sk-ant-test" };

  it("isn't named when it refuses the call", async () => {
    const refusal = { type: "error", error: { type: "rate_limit_error" } };
    const refuse = async () => Response.json(refusal, { status: 429 });
    vi.stubGlobal("fetch", vi.fn(refuse));

    const resp = await worker.fetch(
      pinned("anthropic"),
      paid as never,
      ctx as never,
    );

    expect([resp.status, resp.headers.get("x-fortune-llm-answered")]).toEqual([
      429,
      null,
    ]);
  });

  it("is named when it answers", async () => {
    const reply = { type: "message", content: [{ type: "text", text: "hi" }] };
    vi.stubGlobal("fetch", vi.fn(async () => Response.json(reply)));

    const resp = await worker.fetch(
      pinned("anthropic"),
      paid as never,
      ctx as never,
    );

    expect(resp.headers.get("x-fortune-llm-answered")).toBe("anthropic");
  });

  it("is named on the 502 when its JSON reply won't stream", async () => {
    const broken = new Response("not json", {
      headers: { "content-type": "application/json" },
    });
    vi.stubGlobal("fetch", vi.fn(async () => broken));
    const cached = { ...paid, CACHE_TTL_SECONDS: "60" };
    const req = pinned("anthropic", { stream: true, temperature: 0 });

    const resp = await worker.fetch(req, cached as never, ctx as never);

    expect([resp.status, resp.headers.get("x-fortune-llm-answered")]).toEqual([
      502,
      "anthropic",
    ]);
  });
});
