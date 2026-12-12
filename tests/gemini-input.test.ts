// Pins how buildGeminiInput fills the request around the messages: the
// system prompt, generationConfig, tools and the output schema, so the
// function can be split up safely.
import { describe, it, expect } from "vitest";
import { buildGeminiInput } from "../src/gemini.js";
import type { AnthropicMessagesRequest } from "../src/types.js";

const req = (extra: Record<string, unknown> = {}) =>
  ({
    model: "claude-sonnet-4-6",
    max_tokens: 64,
    messages: [{ role: "user", content: "hi" }],
    ...extra,
  }) as AnthropicMessagesRequest;

const OFF = { thinkingBudget: 0, includeThoughts: false };

describe("buildGeminiInput, around the messages", () => {
  it("keeps only the text blocks of a system array", () => {
    const system = [
      { type: "text", text: "a" },
      { type: "image", source: { type: "base64", media_type: "image/png", data: "x" } },
      { type: "text", text: "b" },
    ];

    const out = buildGeminiInput(req({ system }));

    expect(out.systemInstruction).toEqual({ parts: [{ text: "a" }, { text: "b" }] });
  });

  it("sends no systemInstruction for an empty system string", () => {
    const out = buildGeminiInput(req({ system: "" }));

    expect(out).not.toHaveProperty("systemInstruction");
  });

  it("sends no systemInstruction for a system array with no text", () => {
    const out = buildGeminiInput(req({ system: [] }));

    expect(out).not.toHaveProperty("systemInstruction");
  });

  it("turns thinking off when no model is named", () => {
    const out = buildGeminiInput(req());

    expect(out.generationConfig).toEqual({ maxOutputTokens: 64, thinkingConfig: OFF });
  });

  it("turns thinking off for a 2.5 model", () => {
    const out = buildGeminiInput(req(), "gemini-2.5-flash");

    expect(out.generationConfig).toEqual({ maxOutputTokens: 64, thinkingConfig: OFF });
  });

  it("leaves thinking alone for a -latest model", () => {
    const out = buildGeminiInput(req(), "gemini-flash-latest");

    expect(out.generationConfig).toEqual({ maxOutputTokens: 64 });
  });

  it("passes the sampling settings and stop sequences through", () => {
    const extra = { temperature: 0.3, top_p: 0.9, top_k: 5, stop_sequences: ["END"] };

    const out = buildGeminiInput(req(extra), "gemini-flash-latest");

    expect(out.generationConfig).toEqual({
      maxOutputTokens: 64,
      temperature: 0.3,
      topP: 0.9,
      topK: 5,
      stopSequences: ["END"],
    });
  });

  it("drops an empty stop_sequences list", () => {
    const out = buildGeminiInput(req({ stop_sequences: [] }), "gemini-flash-latest");

    expect(out.generationConfig).toEqual({ maxOutputTokens: 64 });
  });

  it("sends no tools for an empty tools list", () => {
    const out = buildGeminiInput(req({ tools: [], tool_choice: { type: "any" } }));

    expect(Object.keys(out).sort()).toEqual(["contents", "generationConfig"]);
  });

  it("asks for JSON matching the output schema", () => {
    const schema = { type: "object", properties: { n: { type: "integer" } } };
    const extra = { output_config: { format: { type: "json_schema", schema } } };

    const out = buildGeminiInput(req(extra), "gemini-flash-latest");

    expect(out.generationConfig).toEqual({
      maxOutputTokens: 64,
      responseMimeType: "application/json",
      responseSchema: schema,
    });
  });
});
