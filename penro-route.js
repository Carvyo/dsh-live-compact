// Only inspect structured assistant items. Quoted tool output and ordinary
// reasoning text are not evidence of a signed or encrypted prefix.
const present = value => typeof value === "string" && value.trim().length > 0;

// DSH pi-ai keeps native replay flags in an index-aligned envelope,
// separate from the model-visible reasoning text. Never decode or log it.
const boundApis = new Set([
  "anthropic-messages", "openai-responses", "azure-openai-responses", "openai-codex-responses",
  "responses", "magpie-responses",
]);

function protectedReplay({ source, content }) {
  const replay = source?.replayState, response = replay?.response;
  if (source?.kind !== "model" || response?.kind !== "pi-ai" || response.version !== 2 ||
      !boundApis.has(response.api) || !present(source.provider) || !present(source.model) ||
      response.provider !== source.provider || response.model !== source.model ||
      !Array.isArray(replay.blocks) || replay.blocks.length !== content.length ||
      !replay.blocks.every((block, i) => block && block.type === content[i]?.type)) return false;
  return replay.blocks.some(block => block.type === "reasoning" &&
    (block.redacted === true || present(block.thinkingSignature)));
}

function protectedMessage(message) {
  if (message?.role !== "assistant" || !Array.isArray(message.content)) return false;
  if (protectedReplay(message)) return true;
  return message.content.some(block => {
    if (block?.type === "redacted_thinking") return true;
    if (block?.type === "thinking") return present(block.signature);
    return block?.type === "reasoning" && (present(block.encrypted_content) ||
      present(block.encryptedContent) || present(block.signature) || present(block.thinkingSignature));
  });
}

// A signed item must not hide a later continuation in the same history.
function observeReplay(session, message, protectedSoFar) {
  if (message?.role === "assistant" && message.source?.kind === "model" &&
      continuation(message.source.replayState?.response)) continuations.add(session);
  return protectedSoFar || protectedMessage(message);
}

const surfaceChecks = new WeakMap();
function protectedSurface(session) {
  const surface = session.surface;
  const nodes = surface?.nodes;
  if (!nodes || !session.eventAt) return false;
  const generation = surface.contentGeneration ?? surface.replaceGeneration;
  const cached = surfaceChecks.get(session);
  const continuing = generation != null && cached?.generation === generation && cached.count <= nodes.length;
  let found = continuing && cached.protected;
  for (let i = continuing ? cached.count : 0; i < nodes.length; i++) {
    const event = session.eventAt(nodes[i]);
    if (event?.type === "assistant/message") found = observeReplay(session, event.data.message, found);
  }
  surfaceChecks.set(session, { generation, count: nodes.length, protected: found });
  return found;
}

function reasoningModel(model) {
  const name = String(model ?? "").split("/").at(-1);
  if (/^o[34](?:\b|[-_])/i.test(name)) return true;
  const match = /^gpt-(\d+)(?:\.(\d+))?/i.exec(name);
  return !!match && (+match[1] > 6 || (+match[1] === 6 && +match[2] >= 2));
}

function adapter(route) {
  return route?.api ?? route?.adapter?.id ?? route?.adapter ?? route?.apiType;
}

function configuredAdapter(engine, provider, model) {
  for (const layer of engine.providerLayers?.() ?? []) {
    for (const config of [layer.override, layer.inherited]) {
      const entries = config?.providers ?? config?.config?.providers;
      const entry = Array.isArray(entries)
        ? entries.find(p => (p?.id ?? p?.provider ?? p?.name) === provider)
        : entries?.[provider];
      const models = entry?.models;
      const specific = Array.isArray(models) ? models.find(m => m?.id === model) : models?.[model];
      const api = adapter(specific) ?? adapter(entry);
      if (api) return api;
    }
  }
  return adapter(engine.listedProviders?.().find(p => (p.id ?? p.provider) === provider));
}

// The declaration is a transport contract, not evidence that individual
// messages can be replayed. Reject opaque adapter state without decoding it.
const assistantFields = new Set(["id", "role", "source", "content"]);
const sourceFields = new Set(["kind", "provider", "model"]);
const textFields = new Set(["type", "text"]);
const callFields = new Set(["type", "id", "name", "arguments"]);
const only = (value, fields) => Object.keys(value).every(key => fields.has(key));
function plainReplayBlock(block) {
  if (block?.type === "text" || block?.type === "reasoning") return typeof block.text === "string" && only(block, textFields);
  return block?.type === "tool-call" && present(block.id) && present(block.name) &&
    typeof block.arguments === "string" && only(block, callFields);
}
function plainAssistant(message, matches) {
  if (message?.role !== "assistant" || message.source?.kind !== "model" || !matches(message.source) ||
      !only(message, assistantFields) || !only(message.source, sourceFields) || !Array.isArray(message.content)) return false;
  return message.content.every(block => block?.type !== "reasoning" && plainReplayBlock(block));
}

export function continuation(route) {
  return route?.previousResponseId != null || route?.previous_response_id != null ||
    route?.continuationId != null || route?.continuation_id != null ||
    route?.conversation != null || route?.conversationId != null || route?.conversation_id != null ||
    (route?.store != null && route.store !== false);
}

function plainReplay(agent, request, options, selected, matches) {
  const { session } = agent;
  if (selected === null || (selected && !matches(selected)) || continuation(selected) || continuation(agent.options)) return false;
  const { nodes } = session.surface ?? {};
  if (!Array.isArray(nodes) || !Number.isSafeInteger(request.generation) || typeof session.eventAt !== "function") return false;
  const header = session.requestHeader?.()?.config, context = session.requestContext?.();
  if (!matches(header) || !matches(context) || continuation(header) || continuation(context)) return false;
  if (options) {
    if (!matches(options) || !present(session.id) || options.sessionId !== session.id ||
        continuation(options) || !Array.isArray(options.messages) ||
        options.messages.length !== nodes.length || options.messages.some(m =>
          m?.role === "assistant" ? !plainAssistant(m, matches) : !["user", "system", "tool"].includes(m?.role))) return false;
    request.checked = 0;
  }
  // A tool call can introduce replay metadata *after* a fold notice. Inspect
  // newly appended assistant events again before allowing the actual edit.
  if (request.checked == null || request.checked > nodes.length) return false;
  for (let i = request.checked; i < nodes.length; i++) {
    const event = session.eventAt(nodes[i]);
    if (!event || (event.type === "assistant/message" && !plainAssistant(event.data?.message, matches))) return false;
  }
  request.checked = nodes.length;
  return true;
}

// Track only route identity, surface generation and validation flags, never messages.
const requests = new WeakMap();
// A continuation belongs to the session. Surface replacements invalidate
// plain-replay checks but cannot prove a server-side chain has ended.
const continuations = new WeakSet();
export function hasProtectedReplay(session) {
  const request = requests.get(session);
  return protectedSurface(session) || continuations.has(session) || request?.protected === true;
}

export function appendOnlyReason(engine, agent, mode, options, selected, routes = []) {
  const { session } = agent;
  let header, context;
  try {
    header = session.requestHeader?.()?.config;
    context = session.requestContext?.();
    header ??= context;
  } catch {}
  header ??= agent.options ?? {};
  const generation = session.surface?.contentGeneration ?? session.surface?.replaceGeneration;
  let request = requests.get(session);
  if (options) {
    request = {
      provider: options.provider ?? header.provider,
      model: options.model ?? header.model,
      api: adapter(options), generation,
      headerProvider: header.provider, headerModel: header.model, headerApi: adapter(header),
      protected: options.messages?.reduce((found, message) => observeReplay(session, message, found), false) ?? false,
    };
    requests.set(session, request);
  } else if (request && (request.generation !== generation || request.headerProvider !== header.provider ||
      request.headerModel !== header.model || request.headerApi !== adapter(header))) {
    requests.delete(session);
    request = undefined;
  }
  const surfaceProtected = protectedSurface(session);
  const stateful = [options, agent.options, header, context, selected].some(continuation);
  if (stateful) continuations.add(session);
  if (mode === "on") return "forced";
  if (stateful) return "continuation";
  const hold = continuations.has(session) ? "continuation" : null;
  if (hold && (!options || mode === "off" || !routes.length)) return hold;
  if (mode === "off") {
    if (request) request.checked = undefined;
    return null;
  }
  const current = options ?? selected ?? request ?? header;
  const provider = current.provider ?? header.provider;
  const model = current.model ?? header.model;
  const matches = route => route != null && route.model === model && route.provider === provider;
  if ((matches(request) && request.protected) || surfaceProtected) return "protected-replay";
  if (!options && request?.checked != null && !matches(request)) return "responses";
  if (!reasoningModel(model)) return hold;
  const api = adapter(current) ?? (matches(request) ? request.api : undefined) ??
    (matches(header) ? adapter(header) : undefined) ??
    (matches(agent.options) ? adapter(agent.options) : undefined) ??
    configuredAdapter(engine, provider, model) ?? provider;
  const declared = present(provider) && present(model) && routes.some(matches);
  if (!/^(?:openai-|magpie-)?responses$/i.test(api)) return hold ?? (declared && api === provider ? "responses" : null);
  if (declared && matches(request)) {
    try {
      if (plainReplay(agent, request, options, selected, matches)) {
        continuations.delete(session);
        return null;
      }
    } catch { /* Missing route or history is not permission to rewrite. */ }
  }
  if (request) request.checked = undefined;
  return hold ?? "responses";
}

// A post-checkpoint projection is ephemeral. Unlike a first-step edit it
// cannot promise a future signed reply that the same order will be replayed.
// Apply this extra check only to this optimization, not to L2/L3 grants.
const priorRoutes = new WeakMap();
const replayBound = value => boundApis.has(value) ||
  /^(?:anthropic|claude|openai-codex|openai-responses|azure-openai-responses)(?:$|[./:_-])/.test(value);

function signed(block) {
  return block?.redacted === true || block?.signature != null || block?.textSignature != null ||
    block?.thoughtSignature != null || block?.thinkingSignature != null ||
    block?.encrypted_content != null || block?.encryptedContent != null;
}

// Native DeepSeek v1 stores block types even for a plain text response.
// These two transports have no prefix binding in the schemas below. Never
// remove their metadata, infer a grant from a model name, or relax L2/L3.
const replaySource = new Set([...sourceFields, "replayState"]);
const nativeEnvelope = new Set(["response", "blocks"]);
const nativeResponse = new Set(["kind", "version", "model"]);
const nativeBlock = new Set(["type"]);
const localEnvelope = new Set(["response"]);
const localMarker = new Set(["accountGeneration", "afterToolV1"]);
const record = value => value && typeof value === "object" && !Array.isArray(value);

function replayContent(message, blocks) {
  if (!only(message, assistantFields) || !only(message.source, replaySource) || !message.content.length) return false;
  for (const [i, b] of message.content.entries()) {
    if (!plainReplayBlock(b) || (blocks && (!record(blocks[i]) ||
        blocks[i].type !== b.type || !only(blocks[i], nativeBlock)))) return false;
  }
  return true;
}

function nativeReplay(message, replay, response) {
  const { source, content } = message;
  return ["deepseek-account", "deepseek-official", "deepseek"].includes(source.provider) &&
    present(source.model) && response.model === source.model && response.version === 1 &&
    only(replay, nativeEnvelope) && only(response, nativeResponse) &&
    Array.isArray(replay.blocks) && replay.blocks.length === content.length && replayContent(message, replay.blocks);
}

function toolResultId(message) {
  const { source, toolCallId } = message;
  if (source?.kind === "tool" && source.callId === toolCallId && present(toolCallId)) return toolCallId;
}

// The subscription adapter restores a fixed prompt after a tool result. Verify
// that exact adjacency in both a request slice and the durable event log.
// For a batch, afterToolV1 refers to the last result, not the first call.
function matchingTool(source, marker, history, index) {
  if (!history || !Number.isSafeInteger(index)) return false;
  const results = new Set();
  for (let i = index - 1; i >= Math.max(0, index - 4096); i--) {
    let m;
    if (Array.isArray(history)) m = history[i];
    else {
      const e = history.eventAt(i);
      if (!e || e.seq !== i) return false;
      if (e.surfaceOp == null) continue;
      if (e.surfaceOp !== "append") return false;
      m = e.data?.message;
    }
    if (m?.role === "tool") {
      const id = toolResultId(m);
      if (!id || results.has(id) || (!results.size && id !== marker.afterToolV1)) return false;
      results.add(id);
      continue;
    }
    if (!results.size || m?.role !== "assistant" || m.source?.kind !== "model" ||
        m.source.provider !== source.provider || m.source.model !== source.model ||
        m.source.replayState?.response?.accountGeneration !== marker.accountGeneration ||
        !Array.isArray(m.content)) return false;
    // Results may finish out of order. Every advertised ID must occur exactly once.
    for (const block of m.content) {
      if (block?.type === "tool-call" && !results.delete(block.id)) return false;
    }
    return results.size === 0;
  }
  return false;
}

function localToolReplay(message, replay, marker, history, index) {
  const { source, content } = message;
  if (!present(source.provider) || !/^chatgpt-[a-zA-Z0-9_-]+$/.test(source.provider) ||
      source.model !== "gpt-6.3-astra" || !only(replay, localEnvelope) || !only(marker, localMarker) ||
      !present(marker.accountGeneration) || !replayContent(message)) return false;
  const calls = new Set();
  for (const block of content) {
    if (block.type !== "tool-call") continue;
    if (calls.has(block.id)) return false;
    calls.add(block.id);
  }
  if (Object.hasOwn(marker, "afterToolV1")) {
    if (!present(marker.afterToolV1) || !matchingTool(source, marker, history, index)) return false;
  } else if (!calls.size) return false;
  // A newly committed tool call has no results yet. Before the next send,
  // verify the outgoing batch even if no continuation marker ever arrives.
  if (!calls.size || !Array.isArray(history)) return true;
  if (!Number.isSafeInteger(index)) return false;
  for (let i = index + 1; history[i]?.role === "tool"; i++) {
    if (!calls.delete(toolResultId(history[i]))) return false;
  }
  return calls.size === 0;
}

export function prefixReplyApi(source) {
  const api = source?.replayState?.response?.api ?? adapter(source);
  return present(api) ? api.trim().toLowerCase() : undefined;
}

function incompatibleApi(raw, expected) {
  if (!present(raw)) return true;
  const api = raw.trim().toLowerCase();
  return replayBound(api) || (!!expected && api !== expected);
}

// Only a recognized, aligned, unbound replay envelope can cross a projection.
// The same check applies to retained history and to the newly received reply.
export function opaquePrefixMessage(message, history, index, route) {
  if (message?.role !== "assistant") return false;
  const { content, source } = message;
  if (!Array.isArray(content) || protectedMessage(message) || content.some(signed)) return true;
  const replay = source?.replayState;
  const api = adapter(source);
  const expected = route && route.provider === source?.provider && route.model === source?.model ? route.api : undefined;
  if (api != null && incompatibleApi(api, expected)) return true;
  if (replay == null) return false;
  const { response, blocks } = replay;
  if (source.kind !== "model" || !record(replay) || !record(response)) return true;
  if (response.kind === "deepseek-messages" || Object.hasOwn(response, "accountGeneration")) {
    if (route && (source.provider !== route.provider || source.model !== route.model)) return true;
    return response.kind === "deepseek-messages" ? !nativeReplay(message, replay, response) :
      !localToolReplay(message, replay, response, history, index);
  }
  return response.kind !== "pi-ai" || response.version !== 2 ||
    response.provider !== source.provider || response.model !== source.model ||
    response.prefixDigest != null || incompatibleApi(response.api, expected || api?.trim().toLowerCase()) ||
    !Array.isArray(blocks) || blocks.length !== content.length ||
    blocks.some((b, i) => !b || b.type !== content[i]?.type || signed(b));
}

// Some max-tokens attempts carry an API but leave no message on the wire.
// Require the host's omission and keep all independent replay restrictions.
export function invisibleAttempt(session, event) {
  const m = event?.data?.message;
  return event?.type === "assistant/message" && event.surfaceOp === "append" &&
    m?.role === "assistant" && Array.isArray(m.content) && !m.content.length &&
    session.deriveEventMessage?.(event) === null && !opaquePrefixMessage(m, session, event.seq);
}

// Native compaction can hide the only evidence of a custom adapter. Check
// recent committed events, once per checkpoint/route, without retaining text.
function priorRoute(session, provider, model) {
  const cut = session.surface?.nodes?.[1];
  if (!Number.isSafeInteger(cut) || cut < 0) return;
  const checkpoint = session.eventAt(cut)?.data?.source?.compactionId;
  if (!present(checkpoint)) return;
  const found = priorRoutes.get(session);
  if (found?.cut === cut && found.checkpoint === checkpoint &&
      found.provider === provider && found.model === model) return found;
  const result = { cut, checkpoint, provider, model, seen: false, guarded: false };
  for (let i = cut - 1; i >= Math.max(0, cut - 4096); i--) {
    const e = session.eventAt(i);
    if (!e || e.seq !== i) break;
    if (e.type !== "assistant/message") continue;
    const message = e.data?.message, source = message?.source;
    // One provider can serve models backed by different replay protocols.
    if (source?.kind !== "model" || source.provider !== provider || source.model !== model) continue;
    if (invisibleAttempt(session, e)) continue;
    if (opaquePrefixMessage(message, session, i, result)) {
      result.guarded = true;
      break;
    }
    const api = prefixReplyApi(source);
    if (!e.data.interrupted && message.content?.length) result.seen = true;
    if (api && !result.api) result.api = api;
  }
  priorRoutes.set(session, result);
  return result;
}

export function prefixRoute(engine, agent, options) {
  const { provider, model } = options;
  if (!present(provider) || !present(model) || replayBound(provider.trim().toLowerCase()) ||
      /(?:^|[/:])claude(?:$|[-.])/i.test(model)) return;
  const { session } = agent;
  const prior = priorRoute(session, provider, model);
  if (!prior || prior.guarded) return;
  const matching = row => row?.provider === provider && row.model === model ? adapter(row) : undefined;
  let api;
  for (const raw of [adapter(options), matching(session.requestHeader?.()?.config),
    matching(session.requestContext?.()), matching(agent.options), configuredAdapter(engine, provider, model), prior.api]) {
    if (raw == null) continue;
    if (!present(raw)) return;
    const name = raw.trim().toLowerCase();
    if (replayBound(name) || (api && name !== api)) return;
    api = name;
  }
  // Unknown transports need evidence from this exact provider/model pair.
  if (!prior.seen && !["deepseek-account", "deepseek", "openai-completions"].includes(api ?? provider)) return;
  return { provider, model, api: api ?? "" };
}

// An undeclared API may first appear in a reply after the cut. Pin it only
// on this dispatch's route, never in the cached pre-checkpoint scan.
export function checkPrefixHistory(route, messages, start = 0) {
  for (let i = start; i < messages.length; i++) {
    const m = messages[i], source = m?.source;
    if (opaquePrefixMessage(m, messages, i, route)) return false;
    if (!route.api && m?.role === "assistant" && source?.kind === "model" &&
        source.provider === route.provider && source.model === route.model) route.api = prefixReplyApi(source) ?? "";
  }
  return true;
}
