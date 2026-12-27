/**
 * Generic OpenAI-compatible chat-completions adapter. Used by every
 * backend that speaks the canonical OpenAI `/v1/chat/completions` shape
 * over HTTP — Groq, OpenRouter, Cerebras, GitHub Models, Together,
 * Fireworks, etc.
 *
 * The Anthropic→OpenAI *request* translation is shared with the Workers
 * AI path via `buildWorkersAiInput` (the wire shape is identical for the
 * request body). The *response* translation is provider-specific because
 * the canonical OpenAI HTTP response has `choices: [{message, finish_reason}]`,
 * whereas the Workers AI binding returns a flat `{response, tool_calls}`.
 *
 * Streaming is the canonical OpenAI SSE protocol:
 *   data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}
 *   data: {"choices":[{"index":0,"delta":{"tool_calls":[{...}]}}]}
 *   data: [DONE]
 *
 * Tool-call deltas are tricky: OpenAI emits `tool_calls[i].function.arguments`
 * as a stream of *string fragments* (partial JSON), with the `id` and
 * `name` arriving only on the first chunk for that index. We accumulate
 * per-index state and re-emit as Anthropic `input_json_delta` events on
 * the corresponding tool_use content block.
 */

import type {
  AnthropicMessagesRequest,
  AnthropicMessageResponse,
  OpenAIToolCall,
} from "./types.js";
import {
  buildWorkersAiInput,
  openAIStopReason,
  toAnthropicContent,
  unfinishedReplyError,
} from "./workers-ai.js";
import { ghostThoughtFilter, type GhostThoughtFilter } from "./ghost-thought.js";
import { UpstreamError } from "./upstream-error.js";
import { providerAnswered } from "./answered.js";
import {
  messageStartEvent,
  parseSseDataLine,
  readSseFrames,
  randomId,
  keepAliveWriter,
  sseEventWriter,
  sseResponse,
  synthesizeAnthropicSSE,
  writeApiError,
  writeMessageEnd,
  writeUnfinished,
} from "./sse.js";

/**
 * Static config for an OpenAI-compatible backend. The headers map gets
 * merged into the request — OpenRouter wants `HTTP-Referer` and
 * `X-Title`, GitHub Models wants an `api-version`, etc.
 *
 * `extraBody` is shallow-merged into the request JSON. Use it for
 * provider-specific extensions like OpenRouter's `models: []` fallback
 * list, `provider: {...}` routing preferences, or any other field the
 * upstream supports that isn't in the canonical OpenAI shape.
 */
export interface OpenAICompatibleConfig {
  /** Display label used in `model:` on the response and in errors. */
  label: string;
  /** Full URL of the chat-completions endpoint. e.g. https://api.groq.com/openai/v1/chat/completions */
  url: string;
  apiKey: string;
  model: string;
  /** Optional extra headers (auth scheme is `Authorization: Bearer <key>` by default). */
  extraHeaders?: Record<string, string>;
  /** Optional extra request-body fields (shallow-merged into the request JSON). */
  extraBody?: Record<string, unknown>;
  /** Cancels the call when the gateway's time limit for this tier runs out. */
  signal?: AbortSignal;
}

interface OpenAIChoice {
  index: number;
  message: {
    role: "assistant";
    content: string | null;
    tool_calls?: OpenAIToolCall[];
  };
  finish_reason?: string;
}

interface OpenAIChatResponse {
  id?: string;
  /** The model that wrote the reply (OpenRouter names the fallback it used). */
  model?: string;
  choices?: OpenAIChoice[];
  usage?: {
    prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
  };
  error?: { message?: string; type?: string; code?: string };
}

interface OpenAIStreamToolCall {
  index: number;
  id?: string;
  type?: string;
  function?: { name?: string; arguments?: string };
}

interface OpenAIStreamDelta {
  role?: string;
  content?: string | null;
  tool_calls?: OpenAIStreamToolCall[];
}

interface OpenAIStreamChunk {
  id?: string;
  model?: string;
  choices?: Array<{
    index?: number;
    delta?: OpenAIStreamDelta;
    finish_reason?: string | null;
  }>;
  usage?: {
    prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
  };
}

/**
 * Run the request against the configured OpenAI-compatible endpoint and
 * return an Anthropic-shaped Response (JSON message body or SSE stream).
 */
export async function callOpenAICompatible(
  config: OpenAICompatibleConfig,
  req: AnthropicMessagesRequest,
): Promise<Response> {
  // Reuse the Anthropic→OpenAI request translator from the Workers AI
  // path. It produces the canonical chat-completions body shape.
  const body = buildWorkersAiInput(req);
  // The body needs the model name — Workers AI takes that as a separate
  // arg to the binding, but HTTP endpoints expect it inline.

  // fortune_require_tools=true requires buffered (non-streaming) response so
  // we can inspect stop_reason before committing to a response. Force stream=false
  // in that case — mirrors the workers-ai path which already does this for all
  // tool-bearing calls.
  const requireTools =
    Array.isArray(req.tools) &&
    req.tools.length > 0 &&
    (req.metadata as { fortune_require_tools?: boolean } | undefined)?.fortune_require_tools === true;
  const wantsStream = Boolean(body.stream) && !requireTools;

  // Structured output (response_format) is already injected by
  // buildWorkersAiInput above when the request has output_config.
  // extraBody is shallow-merged AFTER model so provider-specific
  // extensions (OpenRouter's `models: []`, `provider: {...}`) override
  // or complement the canonical fields. Order matters: extraBody last
  // lets a provider override stream/model if it really has to.
  const httpBody = { ...body, model: config.model, stream: wantsStream, ...config.extraBody };

  const headers: Record<string, string> = {
    "content-type": "application/json",
    authorization: `Bearer ${config.apiKey}`,
    ...config.extraHeaders,
  };

  const upstream = await fetch(config.url, {
    method: "POST",
    headers,
    body: JSON.stringify(httpBody),
    signal: config.signal,
  });
  if (upstream.ok) providerAnswered(config.signal);

  if (!upstream.ok) {
    throw await UpstreamError.from(config.label, upstream);
  }

  if (wantsStream) {
    if (!upstream.body) {
      throw new Error(`${config.label} stream had no body`);
    }
    return streamOpenAIAsAnthropic(
      upstream.body,
      req.model || config.model,
      config.label,
      config.model,
    );
  }

  const parsed = (await upstream.json()) as OpenAIChatResponse;
  if (parsed.error) {
    throw new Error(`${config.label} error: ${parsed.error.message ?? JSON.stringify(parsed.error)}`);
  }
  const anthropicShape = openAIToAnthropicMessage(
    parsed,
    req.model || config.model,
    config.label,
    config.model,
  );

  // Tool-silence detection. Matches the same opt-in semantics workers-ai
  // and gemini use: callers that require a tool call set
  // metadata.fortune_require_tools=true; a text-only response then
  // throws so the dispatcher falls through to the next tier.
  // `requireTools` is already computed above (and used to suppress streaming).
  if (requireTools && anthropicShape.stop_reason !== "tool_use") {
    throw new Error(
      `${config.label} returned no tool calls though tools were declared and fortune_require_tools=true. ` +
        "Falling through to next tier.",
    );
  }

  // A caller that asked for a stream gets one, even though this reply was
  // read whole to check it for a tool call.
  if (body.stream) return synthesizeAnthropicSSE(anthropicShape);
  return new Response(JSON.stringify(anthropicShape), {
    status: 200,
    headers: { "content-type": "application/json" },
  });
}

/**
 * Translate a non-streaming OpenAI chat-completions response into the
 * Anthropic message shape consumers expect. Throws when the provider cut
 * the reply off, so the chain tries the next tier.
 */
export function openAIToAnthropicMessage(
  resp: OpenAIChatResponse,
  modelLabel: string,
  providerLabel: string,
  /** The provider's model asked for; the reply's own `model` wins. */
  requestedModel: string,
): AnthropicMessageResponse {
  const choice = resp.choices?.[0];
  const msg = choice?.message;
  const text = typeof msg?.content === "string" ? msg.content : "";
  const toolCalls = Array.isArray(msg?.tool_calls) ? msg.tool_calls : [];

  const content = toAnthropicContent(text, toolCalls, resp.model ?? requestedModel);

  const validToolCalls = toolCalls.filter((tc) => tc.function);
  const stopReason = openAIStopReason(choice?.finish_reason, validToolCalls.length);
  if (stopReason === null) {
    throw unfinishedReplyError(providerLabel, choice?.finish_reason);
  }

  return {
    id: resp.id ?? `msg_oai_${randomId()}`,
    type: "message",
    role: "assistant",
    model: modelLabel,
    content,
    stop_reason: stopReason,
    stop_sequence: null,
    usage: {
      input_tokens: resp.usage?.prompt_tokens ?? 0,
      output_tokens: resp.usage?.completion_tokens ?? 0,
    },
  };
}

/**
 * Translate an OpenAI SSE stream into the Anthropic SSE stream shape.
 *
 * Tool-call streaming: OpenAI emits the same tool call across multiple
 * chunks. The first chunk for a given `index` carries `id` and
 * `function.name`; subsequent chunks add `function.arguments` fragments.
 * We accumulate per-index state and re-emit the cleaned-up shape as
 * Anthropic `content_block_*` events.
 */
export function streamOpenAIAsAnthropic(
  upstream: ReadableStream<Uint8Array>,
  modelLabel: string,
  providerLabel: string,
  /** The provider's model asked for; a chunk's own `model` wins. */
  requestedModel: string,
): Response {
  const messageId = `msg_oai_${randomId()}`;

  const downstream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const { writeEvent, sawFrame } = keepAliveWriter(sseEventWriter(controller));

      writeEvent("message_start", messageStartEvent(messageId, modelLabel));

      // Block layout: text block (if any) is index 0; each tool_call gets
      // its own block. We open the text block lazily on first content,
      // and we open tool_use blocks lazily on first delta for that
      // tool_call index. OpenAI tool_call indices are tool-call ordinals
      // within the message, not Anthropic content_block indices, so we
      // maintain a separate map.
      let textBlockIndex: number | null = null;
      let nextBlockIndex = 0;
      let finishReason: string | undefined;
      // A stream that ends with neither [DONE] nor a finish reason was cut.
      let sawDone = false;
      let inputTokens = 0;
      let outputTokens = 0;
      let streamError = false;

      // A tool block opens once its name is known, since Anthropic sends
      // the name only in content_block_start; argument pieces that come
      // first wait in `pending`.
      interface ToolCallState {
        blockIndex: number | null;
        id?: string;
        name?: string;
        pending: string;
        stopped: boolean;
      }
      const toolByIndex = new Map<number, ToolCallState>();
      // Made at the first reply text, for the model the chunks name.
      let servedModel = requestedModel;
      let ghost: GhostThoughtFilter | null = null;

      // Anthropic streams one block at a time, so text after a tool call
      // stops the tool blocks before it opens (fortune-llm#72).
      const stopToolBlocks = () => {
        for (const state of toolByIndex.values()) {
          if (state.stopped || state.blockIndex === null) continue;
          state.stopped = true;
          writeEvent("content_block_stop", {
            type: "content_block_stop", index: state.blockIndex,
          });
        }
      };

      const openTextBlock = () => {
        if (textBlockIndex !== null) return;
        stopToolBlocks();
        textBlockIndex = nextBlockIndex++;
        writeEvent("content_block_start", {
          type: "content_block_start",
          index: textBlockIndex,
          content_block: { type: "text", text: "" },
        });
      };

      const writeText = (text: string) => {
        if (!text) return;
        openTextBlock();
        writeEvent("content_block_delta", {
          type: "content_block_delta",
          index: textBlockIndex as number,
          delta: { type: "text_delta", text },
        });
      };

      const closeTextBlock = () => {
        if (ghost) writeText(ghost.flush());
        if (textBlockIndex === null) return;
        writeEvent("content_block_stop", { type: "content_block_stop", index: textBlockIndex });
        textBlockIndex = null;
      };

      const writeArgs = (index: number, partial: string) => {
        writeEvent("content_block_delta", {
          type: "content_block_delta",
          index,
          delta: { type: "input_json_delta", partial_json: partial },
        });
      };

      /** Writes the block's start and any arguments that waited; a call
       *  that never got a name opens with an empty one at the stream's end. */
      function openToolBlock(state: ToolCallState) {
        if (state.blockIndex !== null) return;
        // Close the text block before opening the first tool block to
        // keep Anthropic's content_block ordering well-formed.
        closeTextBlock();
        state.blockIndex = nextBlockIndex++;
        const id = state.id ?? `toolu_${randomId()}`;
        writeEvent("content_block_start", {
          type: "content_block_start",
          index: state.blockIndex,
          content_block: { type: "tool_use", id, name: state.name ?? "", input: {} },
        });
        if (state.pending) writeArgs(state.blockIndex, state.pending);
        state.pending = "";
      }

      const ensureToolBlock = (
        oaiIndex: number,
        meta: { id?: string; name?: string },
      ): ToolCallState => {
        let state = toolByIndex.get(oaiIndex);
        if (!state) {
          state = { blockIndex: null, pending: "", stopped: false };
          toolByIndex.set(oaiIndex, state);
        }
        // Some providers send the id or name in a later chunk than the
        // call's first one (fortune-llm bug sweep, 2026-12-23).
        if (meta.id && !state.id) state.id = meta.id;
        if (meta.name && !state.name) state.name = meta.name;
        if (state.name) openToolBlock(state);
        return state;
      };

      try {
        await readSseFrames(upstream, (frame) => {
          processFrame(frame);
          sawFrame();
        });
      } catch {
        streamError = true;
        writeApiError(writeEvent, `${providerLabel} stream failed`);
      } finally {
        const cut = !sawDone && finishReason === undefined;
        const toolCalls = toolByIndex.size > 0 ? 1 : 0;
        const stopReason = cut ? null : openAIStopReason(finishReason, toolCalls);
        if (!streamError && stopReason === null) {
          // Already streaming, so no other tier can take over: end on an
          // error the caller sees and retries, not on a clean stop.
          writeUnfinished(writeEvent, providerLabel, finishReason);
        } else if (!streamError) {
          // Close any open blocks, opening a call that never got a name.
          toolByIndex.forEach(openToolBlock);
          stopToolBlocks();
          closeTextBlock();

          writeMessageEnd(writeEvent, stopReason, {
            output_tokens: outputTokens,
            input_tokens: inputTokens,
          });
        }
        try {
          controller.close();
        } catch {
          // already closed
        }
      }

      function processFrame(frame: string) {
        const parsed = parseChunk(frame);
        if (!parsed) return;
        if (parsed.model) servedModel = parsed.model;
        if (parsed.usage) readUsage(parsed.usage);

        const choice = parsed.choices?.[0];
        if (!choice) return;
        if (choice.finish_reason) finishReason = choice.finish_reason;

        const delta = choice.delta;
        if (!delta) return;
        if (typeof delta.content === "string" && delta.content.length > 0) {
          writeContent(delta.content);
        }
        if (Array.isArray(delta.tool_calls)) delta.tool_calls.forEach(writeToolCall);
      }

      /** The frame's chunk, or null for [DONE], an empty or a bad frame. */
      function parseChunk(frame: string): OpenAIStreamChunk | null {
        const payload = parseSseDataLine(frame);
        if (!payload) return null;
        if (payload === "[DONE]") {
          sawDone = true;
          return null;
        }
        try {
          return JSON.parse(payload) as OpenAIStreamChunk;
        } catch {
          return null;
        }
      }

      // Some providers (OpenRouter) emit usage on the final chunk in a
      // top-level `usage` field; others put it on a separate trailing
      // chunk with empty choices. Both are handled.
      function readUsage(usage: NonNullable<OpenAIStreamChunk["usage"]>) {
        if (typeof usage.prompt_tokens === "number") {
          inputTokens = usage.prompt_tokens;
        }
        if (typeof usage.completion_tokens === "number") {
          outputTokens = usage.completion_tokens;
        }
      }

      function writeContent(content: string) {
        outputTokens += Math.max(1, Math.ceil(content.length / 4));
        ghost ??= ghostThoughtFilter(servedModel);
        writeText(ghost.push(content));
      }

      function writeToolCall(tc: OpenAIStreamToolCall) {
        const oaiIndex = typeof tc.index === "number" ? tc.index : 0;
        const state = ensureToolBlock(oaiIndex, {
          id: tc.id,
          name: tc.function?.name,
        });
        const argsFragment = tc.function?.arguments;
        if (typeof argsFragment !== "string" || argsFragment.length === 0) return;
        if (state.blockIndex === null) state.pending += argsFragment;
        else writeArgs(state.blockIndex, argsFragment);
      }
    },
  });

  return sseResponse(downstream);
}
