// Pins how buildGeminiInput turns each Anthropic message into Gemini
// contents (translateMessageToGemini), so it can be split up safely.
import { describe, it, expect } from "vitest";
import { buildGeminiInput } from "../src/gemini.js";
import type { AnthropicMessage, AnthropicMessagesRequest } from "../src/types.js";

const SKIP = "skip_thought_signature_validator";

const contentsOf = (messages: unknown[]) =>
  buildGeminiInput({
    model: "claude-sonnet-4-6",
    max_tokens: 64,
    messages: messages as AnthropicMessage[],
  } as AnthropicMessagesRequest).contents;

const callF = {
  role: "assistant",
  content: [{ type: "tool_use", id: "t1", name: "f", input: {} }],
};

describe("translateMessageToGemini, through buildGeminiInput", () => {
  it("drops a message whose string content is empty", () => {
    const messages = [{ role: "user", content: "" }];

    const contents = contentsOf(messages);

    expect(contents).toEqual([]);
  });

  it("drops empty text blocks and keeps the others in order", () => {
    const messages = [
      {
        role: "user",
        content: [
          { type: "text", text: "" },
          { type: "text", text: "a" },
          { type: "text", text: "b" },
        ],
      },
    ];

    const contents = contentsOf(messages);

    expect(contents).toEqual([
      { role: "user", parts: [{ text: "a" }, { text: "b" }] },
    ]);
  });

  it("defaults a base64 image with no media type to image/png", () => {
    const messages = [
      {
        role: "user",
        content: [{ type: "image", source: { type: "base64", data: "QUJD" } }],
      },
    ];

    const contents = contentsOf(messages);

    expect(contents).toEqual([
      {
        role: "user",
        parts: [{ inlineData: { mimeType: "image/png", data: "QUJD" } }],
      },
    ]);
  });

  it("refuses an image given by URL", () => {
    const messages = [
      {
        role: "user",
        content: [
          { type: "image", source: { type: "url", url: "https://x/y.png" } },
        ],
      },
    ];

    const build = () => contentsOf(messages);

    expect(build).toThrow(/URL-sourced image blocks/);
  });

  it("skips an image with an unknown or missing source", () => {
    const messages = [
      {
        role: "user",
        content: [
          { type: "image", source: { type: "file", file_id: "f1" } },
          { type: "image" },
          { type: "text", text: "see" },
        ],
      },
    ];

    const contents = contentsOf(messages);

    expect(contents).toEqual([{ role: "user", parts: [{ text: "see" }] }]);
  });

  it("sends a tool call with no object input as empty args", () => {
    const messages = [
      {
        role: "assistant",
        content: [{ type: "tool_use", id: "t1", name: "ping", input: "x" }],
      },
    ];

    const contents = contentsOf(messages);

    expect(contents).toEqual([
      {
        role: "model",
        parts: [
          { functionCall: { name: "ping", args: {} }, thoughtSignature: SKIP },
        ],
      },
    ]);
  });

  it("signs the first call even after a text part", () => {
    const messages = [
      {
        role: "assistant",
        content: [
          { type: "text", text: "ok" },
          { type: "tool_use", id: "t1", name: "a", input: { n: 1 } },
          { type: "tool_use", id: "t2", name: "b", input: null },
        ],
      },
    ];

    const contents = contentsOf(messages);

    expect(contents[0]?.parts).toEqual([
      { text: "ok" },
      { functionCall: { name: "a", args: { n: 1 } }, thoughtSignature: SKIP },
      { functionCall: { name: "b", args: {} } },
    ]);
  });

  it("joins a block-list tool result's texts with new lines", () => {
    const messages = [
      callF,
      {
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: "t1",
            content: [
              { type: "text", text: "one" },
              { type: "image", source: {} },
              { type: "text", text: 2 },
              { type: "text", text: "two" },
            ],
          },
        ],
      },
    ];

    const contents = contentsOf(messages);

    expect(contents[1]).toEqual({
      role: "user",
      parts: [
        { functionResponse: { name: "f", response: { result: "one\n\n\ntwo" } } },
      ],
    });
  });

  it("passes an object tool result through as the response", () => {
    const messages = [
      callF,
      {
        role: "user",
        content: [
          { type: "tool_result", tool_use_id: "t1", content: { ok: true } },
        ],
      },
    ];

    const contents = contentsOf(messages);

    expect(contents[1]?.parts).toEqual([
      { functionResponse: { name: "f", response: { ok: true } } },
    ]);
  });

  it("sends an empty response for a tool result with no content", () => {
    const messages = [
      callF,
      { role: "user", content: [{ type: "tool_result", tool_use_id: "t1" }] },
    ];

    const contents = contentsOf(messages);

    expect(contents[1]?.parts).toEqual([
      { functionResponse: { name: "f", response: {} } },
    ]);
  });

  it("names a tool result by its id when no call matches it", () => {
    const messages = [
      {
        role: "user",
        content: [{ type: "tool_result", tool_use_id: "lost", content: "x" }],
      },
    ];

    const contents = contentsOf(messages);

    expect(contents).toEqual([
      {
        role: "user",
        parts: [{ functionResponse: { name: "lost", response: { result: "x" } } }],
      },
    ]);
  });

  it("drops a message holding only blocks Gemini has no part for", () => {
    const messages = [
      { role: "assistant", content: [{ type: "thinking", thinking: "hm" }] },
      { role: "user", content: "next" },
    ];

    const contents = contentsOf(messages);

    expect(contents).toEqual([{ role: "user", parts: [{ text: "next" }] }]);
  });
});
