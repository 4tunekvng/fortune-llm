/**
 * Gemini path. Translates an Anthropic Messages request into Google's
 * generateContent API, runs it (against the free tier), and translates
 * the response back into Anthropic's message / SSE format.
 *
 * Used for capabilities Workers AI can't do well today:
 *   - vision (image content blocks)
 *   - very long contexts beyond Workers AI's reliable window
 *
 * Free tier docs: https://ai.google.dev/pricing — the gateway picks
 * gemini-2.5-flash by default (highest free-tier RPD as of writing).
 */

import type {
  AnthropicMessagesRequest,
  AnthropicMessageResponse,
  AnthropicMessage,
  AnthropicContentBlock,
  AnthropicResponseContentBlock,
  AnthropicStopReason,
  AnthropicTool,
  AnthropicToolChoice,
  GeminiGenerateRequest,
  GeminiContent,
  GeminiPart,
  GeminiResponse,
} from "./types.js";
import { getOutputSchemaObject } from "./structured-output.js";
import { RequestShapeError, UpstreamError } from "./upstream-error.js";
import { providerAnswered } from "./answered.js";
import {
  messageStartEvent,
  parseSseDataLine,
  readSseFrames,
  randomId,
  keepAliveWriter,
  sseEventWriter,
  sseResponse,
  saysSomething,
  synthesizeAnthropicSSE,
  writeApiError,
  writeMessageEnd,
  writeUnfinished,
} from "./sse.js";

const GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta";
export const DEFAULT_GEMINI_MODEL = "gemini-2.5-flash";

// Finish reasons that mean Gemini completed its reply. Any other one, such as
// MALFORMED_FUNCTION_CALL (it tried a tool call and botched it) or SAFETY,
// means the reply was cut off. Passed on as a normal end, it tells an agent
// loop like Claude Code that the model is done: the 2026-11-24 skills-evolution
// runs stopped mid-task on "Let's run a Python script." with no tool call.
const FINISHED_REASONS = new Set(["STOP", "MAX_TOKENS", "STOP_SEQUENCE"]);

function unfinished(reason: string | undefined): boolean {
  return reason !== undefined && !FINISHED_REASONS.has(reason);
}
/**
 * Google's documented stand-in for a function call it did not generate:
 * https://ai.google.dev/gemini-api/docs/thought-signatures (FAQ 1).
 */
const REPLAYED_CALL_SIGNATURE = "skip_thought_signature_validator";
/** Tried in order after DEFAULT_GEMINI_MODEL's free quota is spent. */
export const DEFAULT_GEMINI_FALLBACK_MODELS = "gemini-flash-lite-latest,gemini-flash-latest";

export interface CallGeminiOptions {
  apiKey: string;
  model: string;
  signal?: AbortSignal;
}

/** The text blocks of an Anthropic system prompt, as Gemini parts. */
function systemTextParts(
  system: AnthropicMessagesRequest["system"],
): Array<{ text: string }> {
  if (typeof system === "string") return system ? [{ text: system }] : [];
  if (!Array.isArray(system)) return [];
  const parts: Array<{ text: string }> = [];
  for (const block of system as AnthropicContentBlock[]) {
    if (block.type === "text" && "text" in block && typeof block.text === "string") {
      parts.push({ text: block.text });
    }
  }
  return parts;
}

/** Gemini's generationConfig: the token budget and sampling settings. */
function generationConfigFor(
  req: AnthropicMessagesRequest,
  model: string | undefined,
): GeminiGenerateRequest["generationConfig"] {
  return {
    maxOutputTokens: clampMaxTokens(req.max_tokens),
    // Gemini 2.5's dynamic "thinking" eats from maxOutputTokens. A 200-token
    // max_tokens budget with thinking on can produce only 4-6 visible output
    // tokens (we observed network-agent drafts truncating to "Hey Hannah, it's"
    // with stop_reason=max_tokens). Anthropic-style requests have no thinking
    // field; consumers expect the full max_tokens budget for the response.
    // Disable thinking so the gateway is a faithful proxy of max_tokens.
    // thinkingBudget is a 2.5 setting: newer models (the -latest aliases)
    // reject it with 400 "invalid argument", so they keep their default.
    ...(!model || model.startsWith("gemini-2.5")
      ? { thinkingConfig: { thinkingBudget: 0, includeThoughts: false } }
      : {}),
    ...(typeof req.temperature === "number" ? { temperature: req.temperature } : {}),
    ...(typeof req.top_p === "number" ? { topP: req.top_p } : {}),
    ...(typeof req.top_k === "number" ? { topK: req.top_k } : {}),
    ...(Array.isArray(req.stop_sequences) && req.stop_sequences.length > 0
      ? { stopSequences: req.stop_sequences }
      : {}),
  };
}

/**
 * Build the Gemini generateContent request body from an Anthropic
 * request, including tool declarations, image parts, and tool_use /
 * tool_result history.
 */
export function buildGeminiInput(req: AnthropicMessagesRequest, model?: string): GeminiGenerateRequest {
  const systemParts = systemTextParts(req.system);

  // Pre-scan: build a tool_use_id → tool_name map across all prior
  // assistant messages so we can attach the right name to each
  // tool_result on the user side. Gemini's functionResponse expects the
  // tool name, not the Anthropic id.
  const toolNameById = buildToolUseIdMap(req.messages);

  const contents: GeminiContent[] = [];
  for (const m of req.messages) {
    const translated = translateMessageToGemini(m, toolNameById);
    if (translated) contents.push(translated);
  }

  const out: GeminiGenerateRequest = {
    contents,
    generationConfig: generationConfigFor(req, model),
  };

  if (systemParts.length > 0) {
    out.systemInstruction = { parts: systemParts };
  }

  if (Array.isArray(req.tools) && req.tools.length > 0) {
    out.tools = [{ functionDeclarations: translateToolsToGemini(req.tools) }];
    const toolConfig = translateToolChoiceToGemini(req.tool_choice);
    if (toolConfig) {
      out.toolConfig = toolConfig;
    }
  }

  // Structured output via Anthropic's output_config. Gemini accepts a
  // sanitized JSON-schema subset as responseSchema; the sanitizer
  // already in this file walks the schema and drops fields Gemini
  // rejects (additionalProperties, $defs, etc.). Pair with
  // responseMimeType:application/json so the model emits raw JSON
  // (no markdown fences) — which is what the consumer's SDK then
  // JSON.parses into parsed_output locally.
  const outputSchema = getOutputSchemaObject(req);
  if (outputSchema && out.generationConfig) {
    (out.generationConfig as Record<string, unknown>).responseMimeType = "application/json";
    (out.generationConfig as Record<string, unknown>).responseSchema =
      sanitizeJsonSchemaForGemini(outputSchema);
  }

  return out;
}

/**
 * Translate Anthropic's tool_choice into Gemini's toolConfig.functionCallingConfig.
 *
 * Mapping:
 *   auto   → AUTO  (Gemini decides whether/which tool to use)
 *   any    → ANY   (Gemini must call a tool; any of the declared ones)
 *   none   → NONE  (No tool use; plain text response)
 *   {type:"tool", name:"X"} → ANY with allowedFunctionNames=["X"]
 */
export function translateToolChoiceToGemini(
  choice: AnthropicToolChoice | undefined,
): { functionCallingConfig: { mode: "AUTO" | "ANY" | "NONE"; allowedFunctionNames?: string[] } } | null {
  if (!choice) return null;
  const c = choice as { type?: string; name?: string };
  switch (c.type) {
    case "auto":
      return { functionCallingConfig: { mode: "AUTO" } };
    case "any":
      return { functionCallingConfig: { mode: "ANY" } };
    case "none":
      return { functionCallingConfig: { mode: "NONE" } };
    case "tool":
      if (typeof c.name === "string") {
        return { functionCallingConfig: { mode: "ANY", allowedFunctionNames: [c.name] } };
      }
      return { functionCallingConfig: { mode: "ANY" } };
    default:
      return null;
  }
}

export function translateToolsToGemini(tools: AnthropicTool[]) {
  return tools.map((t) => ({
    name: t.name,
    description: t.description,
    parameters: sanitizeJsonSchemaForGemini(
      (t.input_schema as Record<string, unknown>) ?? { type: "object", properties: {} },
      `tools.${t.name}`,
    ),
  }));
}

/**
 * Gemini's function-calling parameter schema is a strict subset of JSON
 * Schema (modeled after OpenAPI 3.0's Schema object). Anthropic-format
 * tool schemas frequently include keywords Gemini rejects with HTTP 400:
 * `$schema`, `additionalProperties`, `exclusiveMinimum`,
 * `exclusiveMaximum`, `propertyNames`, `patternProperties`, `$defs`, etc.
 *
 * We use an *allowlist* of fields Gemini documents support for — anything
 * not on the list is dropped on the way through. This is more durable
 * than blocklisting because new Anthropic / JSON-Schema keywords don't
 * silently break us in the future.
 *
 * Reference: https://ai.google.dev/api/caching#Schema
 */
const GEMINI_SCHEMA_ALLOWED_FIELDS = new Set([
  "type",
  "format",
  "description",
  "nullable",
  "enum",
  "items",
  "properties",
  "required",
  "minItems",
  "maxItems",
  "minLength",
  "maxLength",
  "pattern",
  "minimum",
  "maximum",
  "multipleOf",
  "title",
  "default",
  "example",
  "anyOf",
]);

/**
 * Walk a JSON Schema node, keep only Gemini-allowed schema keywords, and
 * recursively sanitize the schemas embedded as values:
 *   - `properties`: arbitrary property-name keys; values are sub-schemas
 *   - `items`: single sub-schema
 *   - `anyOf` / `allOf` / `oneOf`: array of sub-schemas
 *
 * The allowlist applies to *schema-keyword* keys, not to arbitrary
 * property names — otherwise we'd erase the user's property names too.
 */
export function sanitizeJsonSchemaForGemini(
  schema: Record<string, unknown>,
  where = "schema",
): Record<string, unknown> {
  const defs = { ...(schema.definitions as object), ...(schema.$defs as object) };
  const out = sanitizeSchemaNode(schema, where, defs as Defs, []);
  return out as Record<string, unknown>;
}

type Defs = Record<string, unknown>;

/**
 * The SDK moves a nested object into `$defs` and points at it with `$ref`
 * (for example a list of objects whose fields carry limits). Gemini takes
 * neither keyword, so the reference is written out in place; dropped, the
 * list's items would reach Gemini with no shape at all. A schema that
 * refers back into itself can't be written out and is refused.
 */
function inlineRef(
  node: Record<string, unknown>,
  defs: Defs,
  path: string,
  seen: string[],
): { node: Record<string, unknown>; seen: string[] } {
  const ref = node.$ref;
  if (typeof ref !== "string") return { node, seen };
  const name = /^#\/(?:\$defs|definitions)\/(.+)$/.exec(ref)?.[1];
  const target = name === undefined ? undefined : defs[decodeURIComponent(name)];
  if (typeof target !== "object" || target === null) return { node, seen };
  if (seen.includes(ref)) {
    throw new RequestShapeError(`Gemini cannot take a recursive schema at ${path}`);
  }
  const { $ref: _ref, ...rest } = node;
  return { node: { ...(target as object), ...rest }, seen: [...seen, ref] };
}

function sanitizeSchemaNode(
  raw: unknown,
  path: string,
  defs: Defs,
  seenRefs: string[],
): unknown {
  if (raw === null || typeof raw !== "object" || Array.isArray(raw)) return raw;
  const asNode = raw as Record<string, unknown>;
  const { node, seen } = inlineRef(asNode, defs, path, seenRefs);
  if (node !== asNode) return sanitizeSchemaNode(node, path, defs, seen);
  rejectFreeFormMap(node as Record<string, unknown>, path);
  rejectNonTextChoices(node as Record<string, unknown>, path);
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(node as Record<string, unknown>)) {
    if (!GEMINI_SCHEMA_ALLOWED_FIELDS.has(k)) continue;
    if (k === "properties") {
      out[k] = sanitizePropertiesMap(v, path, defs, seen);
    } else if (k === "items") {
      out[k] = sanitizeSchemaNode(v, `${path}[]`, defs, seen);
    } else if (k === "anyOf") {
      out[k] = Array.isArray(v)
        ? v.map((s, i) => sanitizeSchemaNode(s, `${path}.anyOf[${i}]`, defs, seen))
        : v;
    } else {
      // type, description, enum (array of primitives), required (array of
      // strings), pattern, minimum/maximum/etc. — pass through unchanged.
      out[k] = v;
    }
  }
  // Gemini has no `const`, and dropping it lets the model answer anything.
  // Its `enum` takes strings only, so a string const becomes a one-value enum.
  const constant = (node as Record<string, unknown>).const;
  if (typeof constant === "string" && !("enum" in out)) out.enum = [constant];
  // The SDK sends `enum` with no `type`; Gemini needs a type on every field
  // and applies `enum` to strings only.
  const strings = Array.isArray(out.enum) &&
    out.enum.every((v) => typeof v === "string");
  if (strings && !("type" in out)) out.type = "string";
  // `.nullable()` arrives as `type: [T, "null"]`; Gemini takes one type plus
  // `nullable: true`.
  if (Array.isArray(out.type)) {
    const rest = out.type.filter((t) => t !== "null");
    if (rest.length < out.type.length) out.nullable = true;
    if (rest.length === 1) {
      out.type = rest[0];
    } else {
      // Several types: Gemini takes one per schema, so offer each as an
      // alternative.
      delete out.type;
      out.anyOf = rest.map((type) => ({ type }));
    }
  }
  return out;
}

/**
 * An object with no fixed keys (`additionalProperties` and no `properties`)
 * is a map Gemini's schema can't express: it drops `additionalProperties`
 * and refuses an object without properties. Throwing before the call moves
 * the chain to the next tier at no cost and names the field.
 */
function rejectFreeFormMap(node: Record<string, unknown>, path: string): void {
  const props = node.properties;
  const hasProps =
    typeof props === "object" && props !== null && Object.keys(props).length > 0;
  // The SDK writes a z.record map as a closed object with no properties and
  // its key rule in the description.
  const sdkRecord =
    node.type === "object" &&
    typeof node.description === "string" &&
    node.description.includes("propertyNames");
  if ((node.additionalProperties || sdkRecord) && !hasProps) {
    throw new RequestShapeError(
      `Gemini cannot take a free-form map (an object with no fixed keys) at ${path}`,
    );
  }
}

/**
 * Gemini's `enum` holds strings only and it has no `const`, so a number or
 * boolean choice (`z.literal(1)`, `z.enum` over numbers) would reach it with
 * no constraint and come back off the schema. Throwing before the call moves
 * the chain on at no cost.
 */
function rejectNonTextChoices(node: Record<string, unknown>, path: string): void {
  const choices = [
    ...("const" in node ? [node.const] : []),
    ...(Array.isArray(node.enum) ? node.enum : []),
  ];
  if (choices.some((c) => typeof c !== "string")) {
    throw new RequestShapeError(
      `Gemini cannot take a non-text enum or const at ${path}`,
    );
  }
}

function sanitizePropertiesMap(
  node: unknown,
  path: string,
  defs: Defs,
  seen: string[],
): Record<string, unknown> {
  if (node === null || typeof node !== "object" || Array.isArray(node)) return {};
  const out: Record<string, unknown> = {};
  for (const [propName, propSchema] of Object.entries(node as Record<string, unknown>)) {
    const where = `${path}.${propName}`;
    out[propName] = sanitizeSchemaNode(propSchema, where, defs, seen);
  }
  return out;
}

function buildToolUseIdMap(messages: AnthropicMessage[]): Map<string, string> {
  const map = new Map<string, string>();
  for (const m of messages) {
    if (m.role !== "assistant" || !Array.isArray(m.content)) continue;
    for (const block of m.content) {
      if (block.type === "tool_use") {
        const tu = block as { id: string; name: string };
        if (typeof tu.id === "string" && typeof tu.name === "string") {
          map.set(tu.id, tu.name);
        }
      }
    }
  }
  return map;
}

function translateMessageToGemini(m: AnthropicMessage, toolNameById: Map<string, string>): GeminiContent | null {
  const role = m.role === "assistant" ? "model" : "user";
  const parts: GeminiPart[] = [];

  if (typeof m.content === "string") {
    if (m.content) parts.push({ text: m.content });
  } else {
    for (const block of m.content) {
      const part = translateBlockToGemini(block, parts, toolNameById);
      if (part) parts.push(part);
    }
  }

  if (parts.length === 0) return null;
  return { role, parts };
}

/** One Anthropic content block as a Gemini part, or null to skip it. */
function translateBlockToGemini(
  block: AnthropicContentBlock,
  partsSoFar: GeminiPart[],
  toolNameById: Map<string, string>,
): GeminiPart | null {
  if (block.type === "text" && "text" in block && typeof block.text === "string") {
    return block.text ? { text: block.text } : null;
  }
  if (block.type === "image") return imagePart(block);
  if (block.type === "tool_use") return functionCallPart(block, partsSoFar);
  if (block.type === "tool_result") return functionResponsePart(block, toolNameById);
  return null;
}

function imagePart(block: AnthropicContentBlock): GeminiPart | null {
  const src = (block as { source?: unknown }).source as
    | { type?: string; media_type?: string; data?: string; url?: string }
    | undefined;
  if (src && src.type === "base64" && typeof src.data === "string") {
    return {
      inlineData: {
        mimeType: src.media_type ?? "image/png",
        data: src.data,
      },
    };
  }
  if (src && src.type === "url") {
    // Gemini's inlineData only accepts base64-encoded bytes. URL-sourced
    // images require the Gemini Files API (upload + fileUri), which this
    // gateway does not implement. Throw so the dispatcher falls through to
    // a backend that can handle arbitrary URL images (e.g. Anthropic).
    throw new Error(
      "Gemini does not support URL-sourced image blocks without the Files API. " +
      "Use base64 encoding or route explicitly to Anthropic.",
    );
  }
  // Unknown source type — silently skip; upstream will likely fail on its own.
  return null;
}

function functionCallPart(
  block: AnthropicContentBlock,
  partsSoFar: GeminiPart[],
): GeminiPart {
  const tu = block as { name: string; input: unknown };
  const args =
    typeof tu.input === "object" && tu.input !== null
      ? (tu.input as Record<string, unknown>)
      : {};
  // Gemini 3+ answers 400 when the first replayed call of a model
  // step has no thought signature. The real one is lost in the
  // Anthropic format (and other tiers never had one), so send
  // Google's documented skip value on that first call only.
  const first = !partsSoFar.some((p) => "functionCall" in p);
  const functionCall = { name: tu.name, args };
  return first
    ? { functionCall, thoughtSignature: REPLAYED_CALL_SIGNATURE }
    : { functionCall };
}

function functionResponsePart(
  block: AnthropicContentBlock,
  toolNameById: Map<string, string>,
): GeminiPart {
  const tr = block as { tool_use_id: string; content: unknown };
  // Gemini's functionResponse uses the tool *name*. Look it up
  // from the prior assistant tool_use blocks; fall back to the id
  // if we somehow can't find it (the model can still associate
  // via positional order in that case).
  const toolName = toolNameById.get(tr.tool_use_id) ?? tr.tool_use_id;
  return {
    functionResponse: {
      name: toolName,
      response: toolResultResponse(tr.content),
    },
  };
}

function toolResultResponse(content: unknown): Record<string, unknown> {
  if (typeof content === "string") return { result: content };
  if (Array.isArray(content)) {
    return { result: content.map(textOfResultBlock).join("\n") };
  }
  if (content && typeof content === "object") {
    return content as Record<string, unknown>;
  }
  return {};
}

function textOfResultBlock(c: unknown): string {
  return typeof c === "object" && c && "text" in c &&
    typeof (c as { text: unknown }).text === "string"
    ? (c as { text: string }).text
    : "";
}

function clampMaxTokens(requested: number): number {
  if (!Number.isFinite(requested) || requested <= 0) return 1024;
  return requested;
}

/**
 * Resolve a comma-separated list of Gemini API keys from env. Accepts
 * either `GEMINI_API_KEYS` (plural) or the legacy `GEMINI_API_KEY`
 * (singular). Returns deduped, trimmed, non-empty keys.
 */
export function resolveGeminiKeys(plural: string | undefined, singular: string | undefined): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  const push = (k: string) => {
    const t = k.trim();
    if (!t) return;
    if (seen.has(t)) return;
    seen.add(t);
    out.push(t);
  };
  if (plural) {
    for (const k of plural.split(",")) push(k);
  }
  if (singular) push(singular);
  return out;
}

/**
 * Call Gemini with key rotation. Tries keys in randomized order. A failure
 * that belongs to one key (quota, rate limit, 401 bad key, 402 no credit)
 * falls through to the next; anything else (bad request, 5xx, network) is
 * thrown immediately
 * because it isn't a key-specific issue — the outer dispatcher will
 * fall to the next tier (workers-ai / openrouter / anthropic).
 *
 * If every key returns a quota error, the last quota error is rethrown
 * so the tier-level circuit-breaker trips for the whole gemini tier
 * (the only remaining option is to wait for quotas to refresh).
 *
 * Why randomize and not round-robin: round-robin needs per-Worker
 * state, which is unreliable on Cloudflare's request-isolation model.
 * Randomization gets roughly the same load distribution at zero coord
 * cost.
 */
export async function callGeminiWithRotation(
  keys: string[],
  model: string,
  req: AnthropicMessagesRequest,
  isKeyError: (err: unknown) => boolean,
  signal?: AbortSignal,
): Promise<Response> {
  if (keys.length === 0) {
    throw new Error("GEMINI_API_KEY not configured");
  }
  const shuffled = shuffleKeys(keys);
  let lastQuotaError: unknown = null;
  for (const apiKey of shuffled) {
    try {
      return await callGemini({ apiKey, model, signal }, req);
    } catch (err) {
      if (isKeyError(err)) {
        lastQuotaError = err;
        continue;
      }
      // Non-quota error — same problem would hit every key (auth / model
      // / request shape) or it's a transient upstream that this tier as
      // a whole should bail on so the dispatcher tries another tier.
      throw err;
    }
  }
  // All keys quota-burned. Re-throw the most recent so the outer
  // dispatcher trips the tier circuit.
  throw lastQuotaError instanceof Error
    ? lastQuotaError
    : new Error("All Gemini keys exhausted (rate limit / quota)");
}

/**
 * Gemini's free quotas are per model: gemini-2.5-flash allows 20 requests a
 * day (measured 2026-11-02), while other models have their own allowance.
 * Try each model in order (keys rotating within each); a quota error or a
 * 404 (Google retires models per account: gemini-2.5-flash-lite answers
 * "no longer available" on ours) moves to the next model, anything else is
 * thrown at once. Only when every model
 * is spent does the last quota error reach the dispatcher and trip the tier.
 */
export async function callGeminiModels(
  keys: string[],
  models: string[],
  req: AnthropicMessagesRequest,
  isKeyError: (err: unknown) => boolean,
  signal?: AbortSignal,
): Promise<{ resp: Response; model: string }> {
  // A quota error wins the final throw, so the tier's circuit trips only when
  // a model was really out of quota, not when every model was just missing.
  let lastQuotaError: unknown = null;
  let lastError: unknown = null;
  for (const model of models) {
    try {
      return {
        resp: await callGeminiWithRotation(keys, model, req, isKeyError, signal),
        model,
      };
    } catch (err) {
      if (!isKeyError(err) && !/Gemini 404/.test(err instanceof Error ? err.message : String(err))) throw err;
      lastError = err;
      if (isKeyError(err)) lastQuotaError = err;
    }
  }
  const final = lastQuotaError ?? lastError;
  throw final instanceof Error ? final : new Error("No Gemini model configured");
}

/** The default first, then the fallbacks (comma-separated), no repeats. */
function configuredGeminiModels(primary: string, fallbacks: string | undefined): string[] {
  const rest = (fallbacks ?? DEFAULT_GEMINI_FALLBACK_MODELS).split(",").map((m) => m.trim()).filter(Boolean);
  return [...new Set([primary, ...rest])];
}

/** The one configured model a caller named in `model`, or null. Only models
 *  the gateway already uses can be pinned, so no caller can pick a costlier
 *  one. Lets an eval test the lite model without spending flash's day. */
export function pinnedGeminiModel(
  primary: string,
  fallbacks: string | undefined,
  requested: unknown,
): string | null {
  if (typeof requested !== "string") return null;
  return configuredGeminiModels(primary, fallbacks).includes(requested) ? requested : null;
}

/** The models to try in order: only the pinned one, else every configured one. */
export function resolveGeminiModels(
  primary: string,
  fallbacks: string | undefined,
  requested?: unknown,
): string[] {
  const pinned = pinnedGeminiModel(primary, fallbacks, requested);
  return pinned ? [pinned] : configuredGeminiModels(primary, fallbacks);
}

function shuffleKeys<T>(arr: T[]): T[] {
  const out = arr.slice();
  for (let i = out.length - 1; i > 0; i--) {
    // crypto.getRandomValues for proper randomness in the Worker runtime.
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    const r = buf[0] ?? 0;
    const j = r % (i + 1);
    const a = out[i] as T;
    const b = out[j] as T;
    out[i] = b;
    out[j] = a;
  }
  return out;
}

export async function callGemini(
  opts: CallGeminiOptions,
  req: AnthropicMessagesRequest,
): Promise<Response> {
  const body = buildGeminiInput(req, opts.model);
  // fortune_require_tools=true requires buffered (non-streaming) response so
  // we can inspect stop_reason before committing to a response. Force stream=false
  // in that case — mirrors the workers-ai path which already does this for all
  // tool-bearing calls.
  const hasTools = Array.isArray(req.tools) && req.tools.length > 0;
  const requireTools =
    hasTools &&
    (req.metadata as { fortune_require_tools?: boolean } | undefined)?.fortune_require_tools === true;
  // A reply that may call a tool is read whole before anything is sent, as on
  // Workers AI, so one Gemini did not finish can still fall through to the
  // next tier; it is streamed back afterwards if the caller asked for that.
  const wantsStream = Boolean(req.stream) && !hasTools;
  const action = wantsStream ? "streamGenerateContent" : "generateContent";
  const url = `${GEMINI_API_BASE}/models/${encodeURIComponent(opts.model)}:${action}${
    wantsStream ? "?alt=sse" : ""
  }`;

  const upstream = await fetch(url, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-goog-api-key": opts.apiKey,
    },
    body: JSON.stringify(body),
    signal: opts.signal,
  });
  if (upstream.ok) providerAnswered(opts.signal);

  if (!upstream.ok) {
    throw await UpstreamError.from("Gemini", upstream);
  }

  if (wantsStream) {
    if (!upstream.body) {
      throw new Error("Gemini stream had no body");
    }
    return streamGeminiAsAnthropic(upstream.body, req.model || opts.model);
  }

  const parsed = (await upstream.json()) as GeminiResponse;
  const finish = parsed.candidates?.[0]?.finishReason;
  if (unfinished(finish)) {
    throw new Error(
      `Gemini did not finish its reply (${finish}). Falling through to next tier.`,
    );
  }
  const anthropicShape = geminiToAnthropicMessage(parsed, req.model || opts.model);
  // A blocked prompt comes back with no candidate and so no finish reason.
  // index.ts rejects an empty reply only when it is JSON, and this one may
  // go back as a stream, so reject it here.
  if (!saysSomething(anthropicShape)) {
    throw new Error("gemini returned an empty reply");
  }

  // Tool-silence detection. Consumers that *must* see tool calls (verified
  // by `metadata.fortune_require_tools=true`) treat a text-only response
  // as a backend weakness — throw so the dispatcher falls through to the
  // next tier (anthropic). Default behaviour is unchanged: silence is OK
  // when the consumer didn't opt in.
  // `requireTools` is already computed above (and used to suppress streaming).
  if (requireTools && anthropicShape.stop_reason !== "tool_use") {
    throw new Error(
      "Gemini returned no tool calls though tools were declared and fortune_require_tools=true. " +
        "Falling through to next tier.",
    );
  }

  if (req.stream) return synthesizeAnthropicSSE(anthropicShape);
  return new Response(JSON.stringify(anthropicShape), {
    status: 200,
    headers: { "content-type": "application/json" },
  });
}

export function geminiToAnthropicMessage(
  result: GeminiResponse,
  modelLabel: string,
): AnthropicMessageResponse {
  const candidate = result.candidates?.[0];
  const content = geminiPartsToContent(candidate?.content?.parts ?? []);
  const hasToolCall = content.some((block) => block.type === "tool_use");
  if (content.length === 0) content.push({ type: "text", text: "" });

  return {
    id: `msg_gm_${randomId()}`,
    type: "message",
    role: "assistant",
    model: modelLabel,
    content,
    stop_reason: geminiStopReason(hasToolCall, candidate?.finishReason),
    stop_sequence: null,
    usage: {
      input_tokens: result.usageMetadata?.promptTokenCount ?? 0,
      output_tokens: result.usageMetadata?.candidatesTokenCount ?? 0,
    },
  };
}

/**
 * Gemini's parts as Anthropic blocks: adjacent text runs join into one
 * text block, and each function call becomes a tool_use block.
 */
function geminiPartsToContent(
  parts: GeminiPart[],
): AnthropicResponseContentBlock[] {
  const content: AnthropicResponseContentBlock[] = [];
  let textBuf = "";
  const flushText = () => {
    if (textBuf) content.push({ type: "text", text: textBuf });
    textBuf = "";
  };
  for (const part of parts) {
    if ("text" in part && typeof part.text === "string") {
      textBuf += part.text;
    } else if ("functionCall" in part) {
      flushText();
      content.push({
        type: "tool_use",
        id: `toolu_${randomId()}`,
        name: part.functionCall.name,
        input: part.functionCall.args ?? {},
      });
    }
  }
  flushText();
  return content;
}

/** A tool call wins; otherwise Gemini's finish reason, end_turn if unknown. */
function geminiStopReason(
  hasToolCall: boolean,
  finishReason: string | undefined,
): AnthropicStopReason {
  if (hasToolCall) return "tool_use";
  if (finishReason === "MAX_TOKENS") return "max_tokens";
  if (finishReason === "STOP_SEQUENCE") return "stop_sequence";
  return "end_turn";
}

/**
 * Translate Gemini's SSE stream (each `data:` frame is a partial
 * GeminiResponse JSON) into Anthropic's SSE event sequence.
 *
 * Gemini's streaming protocol emits incremental candidate.content.parts
 * — we accumulate per-part state so each text or functionCall part
 * becomes one Anthropic content block.
 */
export function streamGeminiAsAnthropic(
  upstream: ReadableStream<Uint8Array>,
  modelLabel: string,
): Response {
  const messageId = `msg_gm_${randomId()}`;

  const downstream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const { writeEvent, sawFrame } = keepAliveWriter(sseEventWriter(controller));

      writeEvent("message_start", messageStartEvent(messageId, modelLabel));

      let blockIndex = -1;
      let currentBlockKind: "text" | "tool_use" | null = null;
      // Anthropic's protocol expects stop_reason="tool_use" when the
      // assistant turn contains any tool_use block. The runner on the
      // consumer side branches on this exact value to decide whether to
      // execute the tool — without it, the chat appears to stall after
      // the model decides to call something. Track whether we ever
      // emitted a tool_use so the finalizer can shape the right reason.
      let emittedToolUse = false;
      let outputTokens = 0;
      let inputTokens = 0;
      let finishReason: string | undefined;
      let streamError = false;

      const closeCurrentBlock = () => {
        if (currentBlockKind !== null) {
          writeEvent("content_block_stop", { type: "content_block_stop", index: blockIndex });
          currentBlockKind = null;
        }
      };

      const openTextBlock = () => {
        if (currentBlockKind !== "text") {
          closeCurrentBlock();
          blockIndex += 1;
          currentBlockKind = "text";
          writeEvent("content_block_start", {
            type: "content_block_start",
            index: blockIndex,
            content_block: { type: "text", text: "" },
          });
        }
      };

      try {
        await readSseFrames(upstream, (frame) => {
          processFrame(frame);
          sawFrame();
        });
      } catch {
        streamError = true;
        writeApiError(writeEvent, "Gemini stream failed");
      } finally {
        // Google documents an empty finishReason as "the model has not
        // stopped generating", so a stream that closes without one was cut.
        const cut = finishReason === undefined;
        if (!streamError && (cut || unfinished(finishReason))) {
          // Already streaming, so no other tier can take over: end on an
          // error the caller sees and retries, not on a clean stop.
          writeUnfinished(writeEvent, "Gemini", finishReason);
        } else if (!streamError) {
          closeCurrentBlock();
          let stopReason: AnthropicStopReason = "end_turn";
          if (finishReason === "MAX_TOKENS") stopReason = "max_tokens";
          if (finishReason === "STOP_SEQUENCE") stopReason = "stop_sequence";
          // tool_use takes precedence over end_turn. Consumer runners
          // (e.g. Anthropic SDK's `messages.stream()`) branch on the
          // accumulated stop_reason to decide whether to execute the
          // tool and re-loop; mis-reporting end_turn here causes the
          // chat to silently stall after a tool call.
          if (emittedToolUse) stopReason = "tool_use";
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
        const payload = parseSseDataLine(frame);
        if (!payload || payload === "[DONE]") return;
        let parsed: GeminiResponse;
        try {
          parsed = JSON.parse(payload) as GeminiResponse;
        } catch {
          return;
        }
        const candidate = parsed.candidates?.[0];
        const parts = candidate?.content?.parts ?? [];
        for (const part of parts) {
          if ("text" in part && typeof part.text === "string" && part.text) {
            openTextBlock();
            outputTokens += Math.max(1, Math.ceil(part.text.length / 4));
            writeEvent("content_block_delta", {
              type: "content_block_delta",
              index: blockIndex,
              delta: { type: "text_delta", text: part.text },
            });
          } else if ("functionCall" in part) {
            closeCurrentBlock();
            blockIndex += 1;
            currentBlockKind = "tool_use";
            emittedToolUse = true;
            const fc = part.functionCall;
            writeEvent("content_block_start", {
              type: "content_block_start",
              index: blockIndex,
              content_block: {
                type: "tool_use",
                id: `toolu_${randomId()}`,
                name: fc.name,
                input: {},
              },
            });
            const argsJson = JSON.stringify(fc.args ?? {});
            writeEvent("content_block_delta", {
              type: "content_block_delta",
              index: blockIndex,
              delta: { type: "input_json_delta", partial_json: argsJson },
            });
            writeEvent("content_block_stop", { type: "content_block_stop", index: blockIndex });
            currentBlockKind = null;
          }
        }
        if (candidate?.finishReason) finishReason = candidate.finishReason;
        if (parsed.usageMetadata?.promptTokenCount) {
          inputTokens = parsed.usageMetadata.promptTokenCount;
        }
        if (parsed.usageMetadata?.candidatesTokenCount) {
          outputTokens = parsed.usageMetadata.candidatesTokenCount;
        }
      }
    },
  });

  return sseResponse(downstream);
}

/**
 * Quick capability sniff: does the request need vision support?
 * Used by the router to prefer Gemini for image-bearing calls.
 */
export function requestHasImage(req: AnthropicMessagesRequest): boolean {
  for (const m of req.messages) {
    if (Array.isArray(m.content)) {
      for (const block of m.content) {
        if (block.type === "image") return true;
      }
    }
  }
  return false;
}
