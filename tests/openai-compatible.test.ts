import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import {
  callOpenAICompatible,
  openAIToAnthropicMessage,
  streamOpenAIAsAnthropic,
} from "../src/openai-compatible.js";
import type { AnthropicMessagesRequest } from "../src/types.js";

const baseReq = (overrides: Partial<AnthropicMessagesRequest> = {}): AnthropicMessagesRequest => ({
  model: "claude-sonnet-4-6",
  max_tokens: 256,
  messages: [{ role: "user", content: "hi" }],
  ...overrides,
});

describe("openAIToAnthropicMessage", () => {
  it("translates a plain text response", () => {
    const out = openAIToAnthropicMessage(
      {
        id: "chatcmpl-123",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "hello there" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 7, completion_tokens: 3 },
      },
      "llama-3.3-70b-versatile",
      "Groq",
      "m",
    );
    expect(out.content).toEqual([{ type: "text", text: "hello there" }]);
    expect(out.stop_reason).toBe("end_turn");
    expect(out.model).toBe("llama-3.3-70b-versatile");
    expect(out.usage).toEqual({ input_tokens: 7, output_tokens: 3 });
    expect(out.id).toBe("chatcmpl-123");
  });

  it("translates a tool-use response", () => {
    const out = openAIToAnthropicMessage(
      {
        choices: [
          {
            index: 0,
            message: {
              role: "assistant",
              content: null,
              tool_calls: [
                {
                  id: "call_abc",
                  type: "function",
                  function: { name: "search", arguments: '{"q":"hi"}' },
                },
              ],
            },
            finish_reason: "tool_calls",
          },
        ],
      },
      "llama-3.3-70b-versatile",
      "Groq",
      "m",
    );
    expect(out.stop_reason).toBe("tool_use");
    expect(out.content).toEqual([
      { type: "tool_use", id: "call_abc", name: "search", input: { q: "hi" } },
    ]);
  });

  it("emits an empty text block when the response is empty (Anthropic SDK requirement)", () => {
    const out = openAIToAnthropicMessage(
      { choices: [{ index: 0, message: { role: "assistant", content: "" }, finish_reason: "stop" }] },
      "llama-3.3-70b-versatile",
      "Groq",
      "m",
    );
    expect(out.content).toEqual([{ type: "text", text: "" }]);
  });

  it("maps finish_reason=length to stop_reason=max_tokens", () => {
    const out = openAIToAnthropicMessage(
      { choices: [{ index: 0, message: { role: "assistant", content: "hi" }, finish_reason: "length" }] },
      "test",
      "Groq",
      "m",
    );
    expect(out.stop_reason).toBe("max_tokens");
  });

  it("emits both text and tool_use blocks in order", () => {
    const out = openAIToAnthropicMessage(
      {
        choices: [
          {
            index: 0,
            message: {
              role: "assistant",
              content: "Let me check.",
              tool_calls: [
                { id: "t1", type: "function", function: { name: "search", arguments: "{}" } },
              ],
            },
            finish_reason: "tool_calls",
          },
        ],
      },
      "test",
      "Groq",
      "m",
    );
    expect(out.content).toEqual([
      { type: "text", text: "Let me check." },
      { type: "tool_use", id: "t1", name: "search", input: {} },
    ]);
    expect(out.stop_reason).toBe("tool_use");
  });
});

describe("openAIToAnthropicMessage on a Gemma 4 ghost thought line", () => {
  it("drops the bare word Gemma 4 can open a reply with", () => {
    const out = openAIToAnthropicMessage(
      {
        model: "google/gemma-4-31b-it:free",
        choices: [{
          index: 0,
          message: { role: "assistant", content: "thought\nBrunch on Sunday?" },
          finish_reason: "stop",
        }],
      },
      "claude-sonnet-4-6",
      "OpenRouter",
      "m",
    );

    expect(out.content).toEqual([{ type: "text", text: "Brunch on Sunday?" }]);
  });

  it("falls back to the model asked for when the reply names none", () => {
    const out = openAIToAnthropicMessage(
      {
        choices: [{
          index: 0,
          message: { role: "assistant", content: "thought\nBrunch?" },
          finish_reason: "stop",
        }],
      },
      "claude-sonnet-4-6",
      "OpenRouter",
      "google/gemma-4-31b-it:free",
    );

    expect(out.content).toEqual([{ type: "text", text: "Brunch?" }]);
  });

  it("keeps a first line saying thought from a model that is not Gemma", () => {
    const out = openAIToAnthropicMessage(
      {
        model: "openai/gpt-oss-120b",
        choices: [{
          index: 0,
          message: { role: "assistant", content: "thought\nbrought\ncaught" },
          finish_reason: "stop",
        }],
      },
      "claude-sonnet-4-6",
      "Groq",
      "m",
    );

    const text = "thought\nbrought\ncaught";
    expect(out.content).toEqual([{ type: "text", text }]);
  });
});

describe("openAIToAnthropicMessage on a reply the provider cut off", () => {
  const replyEnding = (content: string | null, finish: string) => ({
    choices: [
      {
        index: 0,
        message: { role: "assistant" as const, content },
        finish_reason: finish,
      },
    ],
  });

  it("throws when the provider filtered the reply", () => {
    const resp = replyEnding("Let me", "content_filter");

    expect(() => openAIToAnthropicMessage(resp, "m", "OpenRouter", "m")).toThrow(
      /OpenRouter did not finish its reply \(content_filter\)/,
    );
  });

  it("throws when it promised a tool call and sent none", () => {
    const resp = replyEnding("", "tool_calls");

    expect(() => openAIToAnthropicMessage(resp, "m", "Groq", "m")).toThrow(
      /did not finish/,
    );
  });

  it("reports a tool call cut off by the length limit as max_tokens", () => {
    const resp = {
      choices: [
        {
          index: 0,
          message: {
            role: "assistant" as const,
            content: null,
            tool_calls: [
              {
                id: "c1",
                type: "function" as const,
                function: { name: "search", arguments: '{"q":"wea' },
              },
            ],
          },
          finish_reason: "length",
        },
      ],
    };

    const out = openAIToAnthropicMessage(resp, "m", "Groq", "m");

    expect(out.stop_reason).toBe("max_tokens");
  });

  it("still ends the turn when the provider sends no finish reason", () => {
    const resp = {
      choices: [
        { index: 0, message: { role: "assistant" as const, content: "hi" } },
      ],
    };

    const out = openAIToAnthropicMessage(resp, "m", "Groq", "m");

    expect(out.stop_reason).toBe("end_turn");
  });
});

describe("callOpenAICompatible", () => {
  // Use `any` here because vi.spyOn over the CF-typed global fetch
  // produces an intersection type the strict TS config can't narrow.
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let fetchSpy: any;
  beforeEach(() => {
    fetchSpy = vi.spyOn(globalThis, "fetch");
  });
  afterEach(() => {
    fetchSpy.mockRestore();
  });

  it("posts the OpenAI shape and returns Anthropic JSON for a non-streaming response", async () => {
    fetchSpy.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          id: "chatcmpl-1",
          choices: [
            { index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" },
          ],
          usage: { prompt_tokens: 1, completion_tokens: 1 },
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      ),
    );

    const resp = await callOpenAICompatible(
      {
        label: "Groq",
        url: "https://api.groq.com/openai/v1/chat/completions",
        apiKey: "test-key",
        model: "llama-3.3-70b-versatile",
      },
      baseReq(),
    );
    expect(resp.status).toBe(200);

    const call = fetchSpy.mock.calls[0]!;
    const [reqUrl, init] = call as [string, RequestInit];
    expect(reqUrl).toBe("https://api.groq.com/openai/v1/chat/completions");
    expect((init.headers as Record<string, string>).authorization).toBe("Bearer test-key");
    const body = JSON.parse(init.body as string);
    expect(body.model).toBe("llama-3.3-70b-versatile");
    expect(body.messages).toEqual([{ role: "user", content: "hi" }]);

    const json = (await resp.json()) as { content: unknown };
    expect(json.content).toEqual([{ type: "text", text: "ok" }]);
  });

  it("merges extra headers (used by OpenRouter for HTTP-Referer/X-Title)", async () => {
    fetchSpy.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          choices: [
            { index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" },
          ],
        }),
        { status: 200 },
      ),
    );
    await callOpenAICompatible(
      {
        label: "OpenRouter",
        url: "https://openrouter.ai/api/v1/chat/completions",
        apiKey: "or-key",
        model: "meta-llama/llama-3.3-70b-instruct:free",
        extraHeaders: { "HTTP-Referer": "https://example", "X-Title": "test" },
      },
      baseReq(),
    );
    const init = fetchSpy.mock.calls[0]![1] as RequestInit;
    const headers = init.headers as Record<string, string>;
    expect(headers["HTTP-Referer"]).toBe("https://example");
    expect(headers["X-Title"]).toBe("test");
    expect(headers.authorization).toBe("Bearer or-key");
  });

  it("merges extraBody into the request JSON (OpenRouter `models[]` + `provider.sort`)", async () => {
    fetchSpy.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          choices: [
            { index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" },
          ],
        }),
        { status: 200 },
      ),
    );
    await callOpenAICompatible(
      {
        label: "OpenRouter",
        url: "https://x",
        apiKey: "k",
        model: "primary:free",
        extraBody: {
          models: ["primary:free", "fallback1:free", "fallback2:free"],
          provider: { sort: "throughput", allow_fallbacks: true },
        },
      },
      baseReq(),
    );
    const init = fetchSpy.mock.calls[0]![1] as RequestInit;
    const body = JSON.parse(init.body as string);
    expect(body.model).toBe("primary:free");
    expect(body.models).toEqual(["primary:free", "fallback1:free", "fallback2:free"]);
    expect(body.provider).toEqual({ sort: "throughput", allow_fallbacks: true });
  });

  it("throws with the upstream status when the provider returns non-2xx", async () => {
    fetchSpy.mockResolvedValueOnce(new Response("rate limited", { status: 429 }));
    await expect(
      callOpenAICompatible(
        { label: "Groq", url: "https://api.groq.com/openai/v1/chat/completions", apiKey: "k", model: "m" },
        baseReq(),
      ),
    ).rejects.toThrow(/Groq 429/);
  });

  it("treats {error:{...}} JSON bodies on 200 as errors (some providers use that shape)", async () => {
    fetchSpy.mockResolvedValueOnce(
      new Response(JSON.stringify({ error: { message: "model not found" } }), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
    );
    await expect(
      callOpenAICompatible(
        { label: "Groq", url: "https://api.groq.com/openai/v1/chat/completions", apiKey: "k", model: "m" },
        baseReq(),
      ),
    ).rejects.toThrow(/Groq error/);
  });

  it("falls through (throws) when fortune_require_tools=true and the response is text-only", async () => {
    fetchSpy.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          choices: [
            { index: 0, message: { role: "assistant", content: "just talking" }, finish_reason: "stop" },
          ],
        }),
        { status: 200 },
      ),
    );
    await expect(
      callOpenAICompatible(
        { label: "Groq", url: "https://x", apiKey: "k", model: "m" },
        baseReq({
          tools: [{ name: "search", input_schema: { type: "object" } }],
          metadata: { fortune_require_tools: true },
        }),
      ),
    ).rejects.toThrow(/no tool calls/);
  });

  it("throws on a cut-off reply so the next tier answers", async () => {
    fetchSpy.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          choices: [
            {
              index: 0,
              message: { role: "assistant", content: "half" },
              finish_reason: "error",
            },
          ],
        }),
        { status: 200 },
      ),
    );

    const call = callOpenAICompatible(
      { label: "OpenRouter", url: "https://x", apiKey: "k", model: "m" },
      baseReq({ tools: [{ name: "search", input_schema: { type: "object" } }] }),
    );

    await expect(call).rejects.toThrow(/did not finish its reply \(error\)/);
  });

  it("streams a checked reply to a stream caller that needs a tool", async () => {
    fetchSpy.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          choices: [
            {
              index: 0,
              message: {
                role: "assistant",
                content: null,
                tool_calls: [
                  {
                    id: "call_1",
                    type: "function",
                    function: { name: "search", arguments: '{"q":"a"}' },
                  },
                ],
              },
              finish_reason: "tool_calls",
            },
          ],
        }),
        { status: 200 },
      ),
    );

    const resp = await callOpenAICompatible(
      { label: "Groq", url: "https://x", apiKey: "k", model: "m" },
      baseReq({
        stream: true,
        tools: [{ name: "search", input_schema: { type: "object" } }],
        metadata: { fortune_require_tools: true },
      }),
    );
    const text = await resp.text();

    expect(resp.headers.get("content-type")).toMatch(/event-stream/);
    expect(text).toContain('"name":"search"');
    expect(text).toContain('"stop_reason":"tool_use"');
  });

  it("returns SSE for streaming requests", async () => {
    const sseLines = [
      'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}',
      'data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}',
      'data: {"choices":[{"index":0,"delta":{"content":" world"},"finish_reason":"stop"}]}',
      "data: [DONE]",
    ];
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const encoder = new TextEncoder();
        for (const line of sseLines) {
          controller.enqueue(encoder.encode(line + "\n\n"));
        }
        controller.close();
      },
    });
    fetchSpy.mockResolvedValueOnce(
      new Response(stream, {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      }),
    );

    const resp = await callOpenAICompatible(
      { label: "Groq", url: "https://x", apiKey: "k", model: "m" },
      baseReq({ stream: true }),
    );
    expect(resp.headers.get("content-type")).toMatch(/event-stream/);

    const text = await resp.text();
    expect(text).toContain('event: message_start');
    expect(text).toContain('event: content_block_start');
    expect(text).toContain('"text":"hello"');
    expect(text).toContain('"text":" world"');
    expect(text).toContain('event: content_block_stop');
    expect(text).toContain('event: message_delta');
    expect(text).toContain('"stop_reason":"end_turn"');
    expect(text).toContain('event: message_stop');
  });
});

describe("streamOpenAIAsAnthropic", () => {
  const upstreamOf = (frames: string[]) =>
    new ReadableStream<Uint8Array>({
      start(controller) {
        const encoder = new TextEncoder();
        for (const f of frames) controller.enqueue(encoder.encode(f + "\n\n"));
        controller.close();
      },
    });

  it("ends on an error, not a clean stop, when the reply is cut off", async () => {
    const upstream = upstreamOf([
      'data: {"choices":[{"index":0,"delta":{"content":"Let me run"}}]}',
      'data: {"choices":[{"index":0,"delta":{},"finish_reason":"content_filter"}]}',
      "data: [DONE]",
    ]);

    const reply = streamOpenAIAsAnthropic(upstream, "m", "Cerebras", "m");
    const text = await reply.text();

    expect(text).toContain("event: error");
    expect(text).toContain("Cerebras did not finish its reply (content_filter)");
    expect(text).not.toContain("message_stop");
  });

  it("ends on an error when cut with no finish reason or [DONE]", async () => {
    const upstream = upstreamOf([
      'data: {"choices":[{"index":0,"delta":{"content":"Let me"}}]}',
    ]);

    const reply = streamOpenAIAsAnthropic(upstream, "m", "Groq", "m");
    const text = await reply.text();

    expect(text).toContain("Groq did not finish its reply (stream cut off)");
    expect(text).not.toContain("message_stop");
  });

  it("drops the ghost thought line Gemma 4 can open a stream with", async () => {
    const upstream = upstreamOf([
      'data: {"model":"google/gemma-4-31b-it:free",' +
        '"choices":[{"index":0,"delta":{"content":"thought\\n"}}]}',
      'data: {"choices":[{"index":0,"delta":{"content":"Brunch?"},' +
        '"finish_reason":"stop"}]}',
    ]);

    const reply = streamOpenAIAsAnthropic(upstream, "m", "OpenRouter", "m");
    const text = await reply.text();

    expect(text).toContain('"text":"Brunch?"');
    expect(text).not.toContain("thought");
    expect(text.match(/event: content_block_start/g)).toHaveLength(1);
  });

  it("drops a ghost block Gemma 4 writes just before a tool call", async () => {
    // Pieces as Gemma 4 31B sent them through OpenRouter in a Lena eval.
    const upstream = upstreamOf([
      'data: {"choices":[{"index":0,"delta":' +
        '{"content":"I need a few details:\\n\\n"}}]}',
      'data: {"choices":[{"index":0,"delta":{"content":"<|channel>thought\\n"}}]}',
      'data: {"choices":[{"index":0,"delta":{"content":"<channel|>"}}]}',
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1",' +
        '"function":{"name":"search","arguments":"{}"}}]},' +
        '"finish_reason":"tool_calls"}]}',
    ]);

    const reply = streamOpenAIAsAnthropic(upstream, "m", "OpenRouter", "m");
    const text = await reply.text();

    expect(text).toContain('"text":"I need a few details:\\n\\n"');
    expect(text).not.toContain("channel");
    expect(text).toContain('"type":"tool_use"');
  });

  it("drops the word from a stream whose chunks name no model", async () => {
    const upstream = upstreamOf([
      'data: {"choices":[{"index":0,"delta":{"content":"thought\\nBrunch?"},' +
        '"finish_reason":"stop"}]}',
    ]);
    const gemma = "google/gemma-4-31b-it:free";

    const reply = streamOpenAIAsAnthropic(upstream, "m", "OpenRouter", gemma);
    const text = await reply.text();

    expect(text).toContain('"text":"Brunch?"');
    expect(text).not.toContain("thought");
  });

  it("sends held words before a tool call that follows them", async () => {
    const upstream = upstreamOf([
      'data: {"model":"google/gemma-4-31b-it:free",' +
        '"choices":[{"index":0,"delta":{"content":"thou"}}]}',
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1",' +
        '"function":{"name":"search","arguments":"{}"}}]},' +
        '"finish_reason":"tool_calls"}]}',
    ]);

    const reply = streamOpenAIAsAnthropic(upstream, "m", "OpenRouter", "m");
    const text = await reply.text();

    expect(text).toContain('"text":"thou"');
    const toolAt = text.indexOf('"type":"tool_use"');
    expect(text.indexOf('"text":"thou"')).toBeLessThan(toolAt);
  });

  it("stops a tool block before text that follows it opens", async () => {
    const upstream = upstreamOf([
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1",' +
        '"function":{"name":"search","arguments":"{}"}}]}}]}',
      'data: {"choices":[{"index":0,"delta":{"content":"after"}}]}',
      'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}',
    ]);

    const reply = streamOpenAIAsAnthropic(upstream, "m", "Groq", "m");
    const blocks = /"type":"content_block_(start|stop)","index":\d/g;
    const events = (await reply.text()).match(blocks);

    expect(events).toEqual([
      '"type":"content_block_start","index":0',
      '"type":"content_block_stop","index":0',
      '"type":"content_block_start","index":1',
      '"type":"content_block_stop","index":1',
    ]);
  });

  it("opens no text block when the reply is only a tool call", async () => {
    const upstream = upstreamOf([
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1",' +
        '"function":{"name":"search","arguments":"{}"}}]},' +
        '"finish_reason":"tool_calls"}]}',
    ]);

    const reply = streamOpenAIAsAnthropic(upstream, "m", "OpenRouter", "m");
    const text = await reply.text();

    expect(text.match(/event: content_block_start/g)).toHaveLength(1);
    expect(text).toContain('"type":"tool_use"');
  });

  it("sends a ping while the provider streams only reasoning", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    const frames = [
      'data: {"choices":[{"index":0,"delta":{"reasoning":"thinking"}}]}\n\n',
      'data: {"choices":[{"index":0,"delta":{"content":"ok"},' +
        '"finish_reason":"stop"}]}\n\n',
    ];
    const upstream = new ReadableStream<Uint8Array>({
      pull(controller) {
        const frame = frames.shift();
        if (!frame) return controller.close();
        vi.setSystemTime(Date.now() + 1_500);
        controller.enqueue(new TextEncoder().encode(frame));
      },
    });

    const reply = streamOpenAIAsAnthropic(upstream, "m", "Groq", "m");
    const text = await reply.text();
    vi.useRealTimers();

    expect(text).toContain("event: ping");
    expect(text.indexOf("event: ping")).toBeLessThan(text.indexOf('"text":"ok"'));
  });

  it("ends on an error when it promised a tool call and streamed none", async () => {
    const upstream = upstreamOf([
      'data: {"choices":[{"index":0,"delta":{"content":"ok"},' +
        '"finish_reason":"tool_calls"}]}',
      "data: [DONE]",
    ]);

    const reply = streamOpenAIAsAnthropic(upstream, "m", "Groq", "m");
    const text = await reply.text();

    expect(text).toContain("event: error");
    expect(text).not.toContain('"stop_reason":"tool_use"');
  });

  it("reconstructs tool-use deltas split across multiple SSE frames", async () => {
    // OpenAI emits tool_calls with id+name on the first chunk for that
    // index, then function.arguments fragments on subsequent chunks. The
    // stream translator has to accumulate them into one Anthropic
    // content_block_start + N input_json_delta + content_block_stop.
    const frames = [
      'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}',
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_xyz","type":"function","function":{"name":"search","arguments":""}}]}}]}',
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"q"}}]}}]}',
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\":\\"hi\\"}"}}]}}]}',
      'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}',
      "data: [DONE]",
    ];
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const encoder = new TextEncoder();
        for (const line of frames) controller.enqueue(encoder.encode(line + "\n\n"));
        controller.close();
      },
    });
    const resp = streamOpenAIAsAnthropic(stream, "llama-3.3-70b", "Groq", "m");
    const text = await resp.text();

    // The tool_use block should be opened once with id+name, and the
    // arguments should arrive as input_json_delta fragments.
    expect(text).toMatch(/content_block_start[^\n]*"type":"tool_use"[^\n]*"id":"call_xyz"[^\n]*"name":"search"/);
    expect(text).toContain('"partial_json":"{\\"q"');
    expect(text).toContain('"partial_json":"\\":\\"hi\\"}"');
    expect(text).toContain('"stop_reason":"tool_use"');
  });

  it("handles content split across frame boundaries (partial SSE frame mid-chunk)", async () => {
    // Some upstream proxies cut SSE bytes mid-frame. The decoder must
    // buffer and reassemble.
    const encoder = new TextEncoder();
    const frame1 = 'data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}\n';
    const frame2partial = '\ndata: {"choices":[{"index":0,"delta":{"content":" world"';
    const frame2rest = '},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n';
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(frame1));
        controller.enqueue(encoder.encode(frame2partial));
        controller.enqueue(encoder.encode(frame2rest));
        controller.close();
      },
    });
    const resp = streamOpenAIAsAnthropic(stream, "test", "test", "m");
    const text = await resp.text();
    expect(text).toContain('"text":"hello"');
    expect(text).toContain('"text":" world"');
  });

  it("streams every event when the upstream ends lines with CRLF", async () => {
    const body =
      'data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}\r\n\r\n' +
      'data: {"choices":[{"index":0,"delta":{"content":" world"}}]}\r\n\r\n' +
      "data: [DONE]\r\n\r\n";
    const stream = new Response(body).body as ReadableStream<Uint8Array>;

    const text = await streamOpenAIAsAnthropic(stream, "test", "test", "m").text();

    expect(text).toContain('"text":"hello"');
    expect(text).toContain('"text":" world"');
  });
});
