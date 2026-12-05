// Pins how geminiToAnthropicMessage turns a Gemini reply into an Anthropic
// message, so it can be split up safely (fortune-llm#30).
import { describe, it, expect } from "vitest";
import { geminiToAnthropicMessage } from "../src/gemini.js";
import type { GeminiResponse } from "../src/types.js";

const reply = (parts: unknown[], finishReason?: string): GeminiResponse =>
  ({ candidates: [{ content: { parts }, finishReason }] }) as GeminiResponse;

const call = (name: string, args?: unknown) => ({
  functionCall: args === undefined ? { name } : { name, args },
});

describe("geminiToAnthropicMessage, pinned", () => {
  it("gives an empty text block and zero usage for no candidates", () => {
    const result: GeminiResponse = {};

    const msg = geminiToAnthropicMessage(result, "label");

    expect(msg).toEqual({
      id: expect.stringMatching(/^msg_gm_/),
      type: "message",
      role: "assistant",
      model: "label",
      content: [{ type: "text", text: "" }],
      stop_reason: "end_turn",
      stop_sequence: null,
      usage: { input_tokens: 0, output_tokens: 0 },
    });
  });

  it("splits text around a tool call into separate text blocks", () => {
    const result = reply([{ text: "a" }, call("f", { x: 1 }), { text: "b" }]);

    const msg = geminiToAnthropicMessage(result, "m");

    expect(msg.content).toEqual([
      { type: "text", text: "a" },
      {
        type: "tool_use",
        id: expect.stringMatching(/^toolu_/),
        name: "f",
        input: { x: 1 },
      },
      { type: "text", text: "b" },
    ]);
  });

  it("gives a tool call with no args an empty input", () => {
    const result = reply([call("f")]);

    const msg = geminiToAnthropicMessage(result, "m");

    expect(msg.content).toEqual([
      { type: "tool_use", id: expect.any(String), name: "f", input: {} },
    ]);
  });

  it("puts no empty text block between two tool calls", () => {
    const result = reply([{ text: "" }, call("f"), call("g")]);

    const msg = geminiToAnthropicMessage(result, "m");

    expect(msg.content.map((b) => b.type)).toEqual(["tool_use", "tool_use"]);
  });

  it("ignores a part that is neither text nor a function call", () => {
    const result = reply([{ inlineData: { mimeType: "x", data: "y" } }]);

    const msg = geminiToAnthropicMessage(result, "m");

    expect(msg.content).toEqual([{ type: "text", text: "" }]);
  });

  it("reports tool_use even when Gemini also hit MAX_TOKENS", () => {
    const result = reply([call("f")], "MAX_TOKENS");

    const msg = geminiToAnthropicMessage(result, "m");

    expect(msg.stop_reason).toBe("tool_use");
  });

  it("reports end_turn for a finish reason it does not know", () => {
    const result = reply([{ text: "x" }], "SAFETY");

    const msg = geminiToAnthropicMessage(result, "m");

    expect(msg.stop_reason).toBe("end_turn");
  });

  it("reports end_turn when Gemini names no finish reason", () => {
    const result = reply([{ text: "x" }]);

    const msg = geminiToAnthropicMessage(result, "m");

    expect(msg.stop_reason).toBe("end_turn");
  });

  it("counts output tokens alone when the prompt count is missing", () => {
    const result: GeminiResponse = {
      ...reply([{ text: "x" }]),
      usageMetadata: { candidatesTokenCount: 7 },
    };

    const msg = geminiToAnthropicMessage(result, "m");

    expect(msg.usage).toEqual({ input_tokens: 0, output_tokens: 7 });
  });
});
