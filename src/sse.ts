/**
 * Anthropic SSE synthesizer. Given a complete `AnthropicMessageResponse`
 * (already in JSON shape), emit the equivalent Anthropic SSE event
 * stream. Used by the cache layer to serve streaming requests from
 * non-streaming cached entries, and by any future code path that has a
 * full message but needs to deliver it as a stream.
 *
 * Why this exists: the Anthropic SDK's `.stream()` method requires the
 * SSE protocol; it can't consume a raw JSON message. Most consumer
 * traffic is `.stream()` (the SDK's default for chat UIs). Without
 * this synthesizer, the cache would only serve non-streaming requests
 * — missing the bulk of traffic.
 *
 * Event vocabulary (exact match of Anthropic's wire format):
 *   message_start         { message: { id, role, model, content:[], stop_reason:null, ... } }
 *   content_block_start   { index, content_block: { type:"text"|"tool_use", ... } }
 *   content_block_delta   { index, delta: { type:"text_delta", text } | { type:"input_json_delta", partial_json } }
 *   content_block_stop    { index }
 *   message_delta         { delta: { stop_reason, stop_sequence }, usage: {...} }
 *   message_stop          {}
 */

import type { AnthropicMessageResponse } from "./types.js";

const encoder = new TextEncoder();

/** Returns a writer that emits one named SSE event onto the stream. */
export function sseEventWriter(
  controller: ReadableStreamDefaultController<Uint8Array>,
): (event: string, data: unknown) => void {
  return (event, data) => {
    controller.enqueue(
      encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`),
    );
  };
}

/**
 * Writes the error event a stream translator ends on when the provider's
 * stream breaks or stops without finishing, so the caller sees a failure
 * rather than a clean stop.
 */
export function writeApiError(
  writeEvent: (event: string, data: unknown) => void,
  message: string,
): void {
  writeEvent("error", { type: "error", error: { type: "api_error", message } });
}

/** The error for a provider stream that closed before its reply finished. */
export function writeUnfinished(
  writeEvent: (event: string, data: unknown) => void,
  label: string,
  finishReason: string | undefined,
): void {
  writeApiError(
    writeEvent,
    `${label} did not finish its reply (${finishReason ?? "stream cut off"})`,
  );
}

/** Ends a translated stream: the stop reason and usage, then message_stop. */
export function writeMessageEnd(
  writeEvent: (event: string, data: unknown) => void,
  stopReason: string | null,
  usage: { output_tokens: number; input_tokens?: number },
): void {
  writeEvent("message_delta", {
    type: "message_delta",
    delta: { stop_reason: stopReason, stop_sequence: null },
    usage,
  });
  writeEvent("message_stop", { type: "message_stop" });
}

/**
 * Wraps a stream translator's writer so an upstream frame that writes
 * nothing (reasoning the translator drops, a tool call still being built)
 * still shows the stream is alive, with at most one Anthropic `ping` per
 * `everyMs`. The gateway's quiet-gap cut (stream-gate.ts) watches the
 * translated output, not the provider's bytes; the SDK ignores pings.
 */
export function keepAliveWriter(
  writeEvent: (event: string, data: unknown) => void,
  everyMs = 1_000,
  now: () => number = Date.now,
): { writeEvent: (event: string, data: unknown) => void; sawFrame: () => void } {
  let last = now();
  const write = (event: string, data: unknown) => {
    last = now();
    writeEvent(event, data);
  };
  const sawFrame = () => {
    if (now() - last >= everyMs) write("ping", { type: "ping" });
  };
  return { writeEvent: write, sawFrame };
}

/**
 * message_start: the envelope without content. The Anthropic SDK's stream
 * parser uses it to initialize the message that later events fill in.
 * output_tokens starts at 0; the final count arrives via message_delta.
 */
export function messageStartEvent(
  id: string,
  model: string,
  inputTokens = 0,
): unknown {
  return {
    type: "message_start",
    message: {
      id,
      type: "message",
      role: "assistant",
      model,
      content: [],
      stop_reason: null,
      stop_sequence: null,
      usage: { input_tokens: inputTokens, output_tokens: 0 },
    },
  };
}

/** Wrap an SSE byte stream in a response with no-buffering headers. */
export function sseResponse(body: ReadableStream<Uint8Array>): Response {
  return new Response(body, {
    status: 200,
    headers: {
      "content-type": "text/event-stream; charset=utf-8",
      "cache-control": "no-cache, no-transform",
      "x-accel-buffering": "no",
    },
  });
}

/**
 * Split the complete SSE frames off the front of a stream buffer. The SSE
 * spec lets a line end in CRLF, LF or a lone CR, and Google's own Gemini
 * SDK splits on all three, so a "\n\n"-only split would never find a
 * frame break in a CRLF stream and would drop all but its first event.
 * A trailing CR stays in `rest`, since its LF may arrive in the next chunk.
 */
export function splitSseFrames(buffer: string): { frames: string[]; rest: string } {
  const heldCr = buffer.endsWith("\r") ? "\r" : "";
  const body = heldCr ? buffer.slice(0, -1) : buffer;
  const frames = body.replace(/\r\n?/g, "\n").split("\n\n");
  const rest = frames.pop() ?? "";
  return { frames, rest: rest + heldCr };
}

/**
 * Read an upstream SSE byte stream to the end, calling `onFrame` once per
 * complete frame. A final frame with no closing blank line is still
 * delivered. Read errors propagate to the caller.
 */
export async function readSseFrames(
  upstream: ReadableStream<Uint8Array>,
  onFrame: (frame: string) => void,
): Promise<void> {
  const decoder = new TextDecoder();
  const reader = upstream.getReader();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      const split = splitSseFrames(buffer);
      buffer = split.rest;
      split.frames.forEach(onFrame);
      if (done) break;
    }
    if (buffer.trim()) onFrame(buffer.trim());
  } finally {
    reader.releaseLock();
  }
}

/** The payload of the first `data:` line in one SSE frame, if any. */
export function parseSseDataLine(frame: string): string | null {
  const lines = frame.split(/\r\n?|\n/);
  for (const line of lines) {
    if (line.startsWith("data:")) return line.slice(5).trim();
  }
  return null;
}

/** 12 random hex characters for synthesized message and tool ids. */
export function randomId(): string {
  const buf = new Uint8Array(6);
  crypto.getRandomValues(buf);
  return Array.from(buf, (b) => b.toString(16).padStart(2, "0")).join("");
}

/**
 * Whether a reply has anything in it: a tool call or non-blank text. A blank
 * one, stored as chat history, makes the Anthropic API reject later turns.
 */
export function saysSomething(message: AnthropicMessageResponse): boolean {
  const blocks = Array.isArray(message.content) ? message.content : [];
  return blocks.some((b) => b.type !== "text" || b.text.trim() !== "");
}

export function synthesizeAnthropicSSE(message: AnthropicMessageResponse): Response {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      const writeEvent = sseEventWriter(controller);

      writeEvent(
        "message_start",
        messageStartEvent(message.id, message.model, message.usage.input_tokens),
      );

      // Per-block: open, emit content as a single delta, close. We don't
      // chunk the text into multiple small deltas because (a) the cache
      // hit case is microsecond-fast anyway so there's no UX benefit to
      // artificial chunking, and (b) splitting unicode safely adds
      // surface area without benefit.
      // Only text and tool calls are replayed, so number the blocks written:
      // a skipped thinking block left a gap, and the SDK then dropped the
      // answer's text.
      const replayed = message.content.filter(
        (block) => block.type === "text" || block.type === "tool_use",
      );
      replayed.forEach((block, index) => {
        if (block.type === "text") {
          writeEvent("content_block_start", {
            type: "content_block_start",
            index,
            content_block: { type: "text", text: "" },
          });
          if (block.text) {
            writeEvent("content_block_delta", {
              type: "content_block_delta",
              index,
              delta: { type: "text_delta", text: block.text },
            });
          }
          writeEvent("content_block_stop", { type: "content_block_stop", index });
        } else if (block.type === "tool_use") {
          writeEvent("content_block_start", {
            type: "content_block_start",
            index,
            content_block: { type: "tool_use", id: block.id, name: block.name, input: {} },
          });
          const argsJson = JSON.stringify(block.input ?? {});
          writeEvent("content_block_delta", {
            type: "content_block_delta",
            index,
            delta: { type: "input_json_delta", partial_json: argsJson },
          });
          writeEvent("content_block_stop", { type: "content_block_stop", index });
        }
      });

      writeEvent("message_delta", {
        type: "message_delta",
        delta: {
          stop_reason: message.stop_reason,
          stop_sequence: message.stop_sequence,
        },
        usage: {
          output_tokens: message.usage.output_tokens,
          input_tokens: message.usage.input_tokens,
        },
      });

      writeEvent("message_stop", { type: "message_stop" });

      controller.close();
    },
  });

  return sseResponse(stream);
}
