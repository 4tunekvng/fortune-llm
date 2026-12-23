import { describe, it, expect } from "vitest";
import { streamOpenAIAsAnthropic } from "../src/openai-compatible.js";

// Pins the exact events streamOpenAIAsAnthropic writes for each kind of
// upstream frame, so a refactor of its frame handling changes nothing.
const upstreamOf = (frames: string[]) =>
  new ReadableStream<Uint8Array>({
    start(controller) {
      const encoder = new TextEncoder();
      for (const f of frames) controller.enqueue(encoder.encode(f + "\n\n"));
      controller.close();
    },
  });

const eventsOf = async (frames: string[]) => {
  const reply = streamOpenAIAsAnthropic(upstreamOf(frames), "m", "Groq", "m");
  return (await reply.text())
    .split("\n")
    .filter((line) => line.startsWith("data: "))
    .map((line) => line.slice(6))
    .map((data) => data.replace(/msg_oai_\w+/g, "MSG"))
    .map((data) => data.replace(/toolu_\w+/g, "TOOLU"));
};

describe("streamOpenAIAsAnthropic frame handling", () => {
  it("reads usage, skips bad frames and counts streamed text", async () => {
    const frames = [
      "data: not json",
      'data: {"choices":[]}',
      'data: {"choices":[{"index":0}]}',
      'data: {"choices":[{"index":0,"delta":{"content":""}}]}',
      'data: {"choices":[{"index":0,"delta":{"content":"hello there"}}]}',
      'data: {"model":"x","choices":[],"usage":{"prompt_tokens":11}}',
      'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],' +
        '"usage":{"completion_tokens":"n"}}',
      "data: [DONE]",
    ];

    const events = await eventsOf(frames);

    expect(events).toEqual([
      '{"type":"message_start","message":{"id":"MSG","type":"message",' +
        '"role":"assistant","model":"m","content":[],"stop_reason":null,' +
        '"stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}}',
      '{"type":"content_block_start","index":0,' +
        '"content_block":{"type":"text","text":""}}',
      '{"type":"content_block_delta","index":0,' +
        '"delta":{"type":"text_delta","text":"hello there"}}',
      '{"type":"content_block_stop","index":0}',
      '{"type":"message_delta","delta":{"stop_reason":"end_turn",' +
        '"stop_sequence":null},"usage":{"output_tokens":3,"input_tokens":11}}',
      '{"type":"message_stop"}',
    ]);
  });

  it("lets a usage chunk's completion count replace the estimate", async () => {
    const frames = [
      'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}',
      'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],' +
        '"usage":{"prompt_tokens":4,"completion_tokens":9}}',
    ];

    const events = await eventsOf(frames);

    expect(events.at(-2)).toBe(
      '{"type":"message_delta","delta":{"stop_reason":"end_turn",' +
        '"stop_sequence":null},"usage":{"output_tokens":9,"input_tokens":4}}',
    );
  });

  it("names a tool call whose name comes after its first chunk", async () => {
    const frames = [
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[' +
        '{"index":0,"id":"call_1","type":"function","function":{"arguments":""}}]}}]}',
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,' +
        '"function":{"name":"get_weather","arguments":"{\\"city\\":\\"Lagos\\"}"}}]}}]}',
      'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}',
      "data: [DONE]",
    ];

    const events = await eventsOf(frames);

    expect(events.slice(1, 3)).toEqual([
      '{"type":"content_block_start","index":0,"content_block":' +
        '{"type":"tool_use","id":"call_1","name":"get_weather","input":{}}}',
      '{"type":"content_block_delta","index":0,"delta":' +
        '{"type":"input_json_delta","partial_json":"{\\"city\\":\\"Lagos\\"}"}}',
    ]);
  });

  it("opens a tool call that never gets a name when the stream ends", async () => {
    const frames = [
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[' +
        '{"index":0,"id":"c","function":{"arguments":"{}"}}]}}]}',
      'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}',
    ];

    const events = await eventsOf(frames);

    expect(events.slice(1, 4)).toEqual([
      '{"type":"content_block_start","index":0,"content_block":' +
        '{"type":"tool_use","id":"c","name":"","input":{}}}',
      '{"type":"content_block_delta","index":0,"delta":' +
        '{"type":"input_json_delta","partial_json":"{}"}}',
      '{"type":"content_block_stop","index":0}',
    ]);
  });

  it("builds tool blocks from split, unnumbered and nameless chunks", async () => {
    const frames = [
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[' +
        '{"function":{"arguments":""}}]}}]}',
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[' +
        '{"index":0,"id":"late",' +
        '"function":{"name":"late","arguments":"{\\"a\\""}}]}}]}',
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[' +
        '{"index":1,"id":"c2","function":{"name":"two","arguments":":1}"}},' +
        '{"index":0,"function":{"arguments":":1}"}}]}}]}',
      'data: {"choices":[{"index":0,"delta":{"tool_calls":"no"},' +
        '"finish_reason":"tool_calls"}]}',
    ];

    const events = await eventsOf(frames);

    expect(events.slice(1)).toEqual([
      '{"type":"content_block_start","index":0,"content_block":' +
        '{"type":"tool_use","id":"late","name":"late","input":{}}}',
      '{"type":"content_block_delta","index":0,' +
        '"delta":{"type":"input_json_delta","partial_json":"{\\"a\\""}}',
      '{"type":"content_block_start","index":1,"content_block":' +
        '{"type":"tool_use","id":"c2","name":"two","input":{}}}',
      '{"type":"content_block_delta","index":1,' +
        '"delta":{"type":"input_json_delta","partial_json":":1}"}}',
      '{"type":"content_block_delta","index":0,' +
        '"delta":{"type":"input_json_delta","partial_json":":1}"}}',
      '{"type":"content_block_stop","index":0}',
      '{"type":"content_block_stop","index":1}',
      '{"type":"message_delta","delta":{"stop_reason":"tool_use",' +
        '"stop_sequence":null},"usage":{"output_tokens":0,"input_tokens":0}}',
      '{"type":"message_stop"}',
    ]);
  });
});
