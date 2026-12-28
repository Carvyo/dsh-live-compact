import assert from "node:assert/strict";
import test from "node:test";
import { compactPrefixMessages } from "../compact-prefix.js";

const kinds = messages => messages.map(m => m.source.kind);
const text = value => [{ type: "text", text: value }];
const message = (kind, source = {}, role = "user") =>
  ({ id: kind, role, source: { kind, ...source }, content: text(kind) });

function fixture() {
  const head = message("system-prompt", {}, "system");
  const checkpoint = message("compact-checkpoint", { compactionId: "c" });
  const task = message("user");
  const rules = message("agent-instructions", {
    form: "instructions", baseline: true, baselineIdentity: "project",
    changes: [{ action: "set", path: "AGENTS.md", digest: "current" }],
  });
  const catalog = message("skill-catalog", {
    form: "catalog", update: true, entries: [{ name: "translate", description: "Translate" }],
  });
  const runtime = message("runtime-context", { form: "snapshot", sections: [{ name: "mode", text: "now" }] });
  const time = message("time-context", { form: "snapshot", sections: [] });
  const call = { ...message("model", {}, "assistant"), content: [{ type: "tool-call", id: "t" }] };
  const result = { ...message("result", {}, "tool"), callId: "t" };
  const batch = [task, rules, runtime, catalog, time];
  const messages = [head, checkpoint, call, result, ...batch];
  const events = {
    2: { type: "user/message", data: structuredClone(rules) },
    3: { type: "user/message", data: structuredClone(catalog) },
    19: { type: "compaction/summary", data: { compactionId: "c", shadowedSeqs: [2, 3] } },
    20: { type: "user/message", surfaceOp: { op: "replace", startSeq: 2, endSeq: 3 },
      sourceEventSeqs: [18, 19, 2, 3], data: checkpoint },
    26: { type: "system/message", data: { message: head } },
  };
  batch.forEach((data, i) => { events[27 + i] = { type: "user/message", surfaceOp: "append", data }; });
  for (let seq = 21; seq < 32; seq++) events[seq] = { seq, ...(events[seq] ?? { type: "step/start", data: { turn: 3, step: 1 } }) };
  const session = {
    id: "session", seq: 32, inheritedEventCount: 0, eventAt: seq => events[seq], deriveMessages: () => messages,
    surface: { nodes: [26, 20, 14, 16, 27, 28, 29, 30, 31] },
  };
  return { session, events, messages, head, checkpoint, call, result, task, rules, runtime, catalog, time };
}

test("project only fresh, complete blocks and keep the exact checkpoint, tools, task and snapshots", () => {
  const x = fixture();
  const before = structuredClone(x.messages);
  const out = compactPrefixMessages(x.session, Object.freeze(x.messages));
  const expected = [x.head, x.rules, x.catalog, x.checkpoint, x.call, x.result, x.task, x.runtime, x.time];
  assert.ok(Object.isFrozen(out));
  assert.equal(out.length, expected.length);
  expected.forEach((m, i) => assert.equal(out[i], m));
  assert.deepEqual(x.messages, before);
  assert.equal(compactPrefixMessages(x.session, out), out);
  assert.deepEqual(compactPrefixMessages(x.session, structuredClone(x.messages)), out);
});

test("a shorter summary window can only use messages actually selected by DSH", () => {
  const x = fixture();
  const beforeRules = x.messages.slice(0, 5);
  assert.equal(compactPrefixMessages(x.session, beforeRules), beforeRules);
  const shorter = x.messages.slice(0, 7);
  assert.deepEqual(compactPrefixMessages(x.session, shorter),
    [x.head, x.rules, x.checkpoint, x.call, x.result, x.task, x.runtime]);
  for (let end = 2; end <= x.messages.length; end++) {
    const selected = structuredClone(x.messages.slice(0, end));
    const out = compactPrefixMessages(x.session, selected);
    const expected = [0, 5, 7, 1, 2, 3, 4, 6, 8].filter(i => i < end);
    assert.equal(out.length, selected.length);
    expected.forEach((index, i) => assert.equal(out[i], selected[index]));
  }
  const mismatched = structuredClone(shorter);
  mismatched[4].content = text("not the selected task");
  assert.equal(compactPrefixMessages(x.session, mismatched), mismatched);
});

function interrupted(empty = false) {
  const x = fixture();
  const next = { ...message("user"), id: "retry" };
  const step = { turn: 4, step: 1 };
  Object.assign(x.events, {
    14: { type: "assistant/message", data: { message: x.call } },
    16: { type: "tool/result", data: { message: x.result } },
    32: { type: "request/header" },
    33: empty
      ? { type: "assistant/message", surfaceOp: "append", data: { ...step, message: { role: "assistant", content: [] } } }
      : { type: "assistant/attempt", data: step },
    34: { type: "step/end", data: step },
    35: { type: "turn/end", data: { turn: 4 } },
    36: { type: "turn/start", data: { turn: 5 } },
    37: { type: "step/start", data: { turn: 5, step: 1 } },
    38: { type: "user/message", surfaceOp: "append", data: next },
  });
  x.session.seq = 38;
  x.session.deriveEventMessage = e => {
    const m = e.type === "user/message" ? e.data : e.data.message;
    return m.content.length ? m : null;
  };
  if (empty) x.session.surface.nodes.push(33);
  x.session.surface.nodes.push(38);
  x.messages.push(next);
  return x;
}

test("a failed attempt or an empty response ends the first admission even without a visible reply", () => {
  for (const empty of [false, true]) {
    const x = interrupted(empty);
    for (const size of [5, 7, 9, 10]) {
      const input = structuredClone(x.messages.slice(0, size));
      const out = compactPrefixMessages(x.session, input);
      const order = [0, 5, 7, 1, 2, 3, 4, 6, 8, 9].filter(i => i < size);
      assert.equal(out.length, size);
      order.forEach((index, i) => assert.equal(out[i], input[index]));
    }
  }
});

test("empty assistant nodes in the retained tail and later history stay off the wire", () => {
  const x = interrupted(true);
  x.events[17] = structuredClone(x.events[33]);
  x.session.surface.nodes.splice(4, 0, 17);
  x.events[39] = structuredClone(x.events[33]);
  x.session.surface.nodes.push(39);
  x.session.seq = 39;
  assert.deepEqual(compactPrefixMessages(x.session, x.messages),
    [x.head, x.rules, x.catalog, x.checkpoint, x.call, x.result, x.task, x.runtime, x.time, x.messages.at(-1)]);
});

test("an empty first reply cannot make later injections look like the original admission", () => {
  const x = interrupted(true);
  x.events[23] = structuredClone(x.events[33]);
  x.session.surface.nodes.splice(4, 0, 23);
  assert.equal(compactPrefixMessages(x.session, x.messages), x.messages);
});

test("unproven gaps and unrecognized or mismatched projections preserve the request", () => {
  for (const edit of [
    x => { delete x.events[33]; },
    x => { x.events[33].type = "user/message"; },
    x => { x.events[34].data = { turn: 5, step: 1 }; },
    x => { x.events[37].type = "turn/start"; },
    x => { x.events[38].data = x.task; },
  ]) {
    const x = interrupted();
    edit(x);
    assert.equal(compactPrefixMessages(x.session, x.messages), x.messages, String(edit));
  }
  for (const edit of [
    x => { x.events[17].type = "developer/message"; },
    x => { x.events[17].surfaceOp = "replace"; },
    x => { x.events[17].data.message.content = text("actually visible"); },
    x => { x.events[16].data.message = x.call; },
    x => { delete x.session.deriveEventMessage; },
  ]) {
    const x = interrupted(true);
    x.events[17] = structuredClone(x.events[33]);
    x.session.surface.nodes.splice(4, 0, 17);
    edit(x);
    const selected = x.messages.slice(0, 7);
    assert.equal(compactPrefixMessages(x.session, selected), selected, String(edit));
  }
});

test("relay tasks and an initial complete catalog can reuse the prefix", () => {
  const x = fixture();
  x.task.source = { kind: "agent-message", form: "relay", senderSessionId: "parent" };
  delete x.catalog.source.update;
  const out = compactPrefixMessages(x.session, x.messages);
  assert.deepEqual(out.slice(0, 4), [x.head, x.rules, x.catalog, x.checkpoint]);
  assert.equal(out[6], x.task);
});

test("an incomplete, empty or ambiguous catalog stays in place without displacing complete instructions", () => {
  for (const edit of [{ incomplete: true }, { entries: [] }, { delta: true }, { update: "maybe" }]) {
    const x = fixture();
    Object.assign(x.catalog.source, edit);
    assert.deepEqual(compactPrefixMessages(x.session, x.messages),
      [x.head, x.rules, x.checkpoint, x.call, x.result, x.task, x.runtime, x.catalog, x.time]);
  }
});

test("later updates stay appended without undoing the projected prefix in either request", () => {
  for (const kind of ["skill-catalog", "agent-instructions"]) {
    const x = fixture();
    const previous = compactPrefixMessages(x.session, x.messages);
    const next = { ...message(kind), id: "new" };
    x.messages.push(message("reply", {}, "assistant"), next);
    x.session.surface.nodes.push(33, 39);
    const out = compactPrefixMessages(x.session, x.messages);
    assert.deepEqual(out.slice(0, -2), previous);
    assert.equal(out.at(-1), next);
    const selected = x.messages.slice(0, -1);
    assert.deepEqual(compactPrefixMessages(x.session, selected), out.slice(0, -1));
  }
});

test("a new rule must match the actual pre-checkpoint instructions, not just the workspace identity", () => {
  for (const edit of [
    x => { x.events[2].data.source.changes[0].digest = "old"; },
    x => { x.events[2].data.content = text("old rule"); },
    x => { x.events[2].data.source.baselineIdentity = "different"; },
    x => { x.events[2].data.source.changes[0].action = "remove"; },
    x => { delete x.events[2]; },
    x => { delete x.events[19].data.shadowedSeqs; },
    x => { x.events[19].data.shadowedSeqs[0] = 28; },
    x => { x.events[20].surfaceOp.startSeq = 5; },
    x => { x.events[20].sourceEventSeqs[2] = 4; },
    x => { x.session.inheritedEventCount = 3; },
    x => { x.events[20].sourceEventSeqs.pop(); },
  ]) {
    const x = fixture();
    edit(x);
    assert.equal(compactPrefixMessages(x.session, x.messages), x.messages, String(edit));
  }
});

test("do not reuse a mixed baseline or a retained older instruction", () => {
  const x = fixture();
  x.events[4] = { type: "user/message", data: message("agent-instructions", { form: "instructions" }) };
  x.events[19].data.shadowedSeqs.push(4);
  x.events[20].sourceEventSeqs.push(4);
  x.events[20].surfaceOp.endSeq = 4;
  assert.equal(compactPrefixMessages(x.session, x.messages), x.messages);
  const y = fixture();
  y.messages.splice(2, 0, { ...message("agent-instructions"), id: "older" });
  y.session.surface.nodes.splice(2, 0, 10);
  assert.equal(compactPrefixMessages(y.session, y.messages), y.messages);
});

test("index an immutable checkpoint once per session, never cache a request or reuse a stale event list", () => {
  const x = fixture();
  const seqs = Object.freeze([2, 5, 3]);
  x.events[5] = { type: "assistant/message" };
  const replace = () => {
    x.events[19] = Object.freeze({ ...x.events[19], data: { compactionId: "c", shadowedSeqs: seqs } });
    x.events[20] = Object.freeze({ ...x.events[20], sourceEventSeqs: Object.freeze([18, 19, ...seqs]) });
  };
  replace();
  let visits = 0;
  x.session.eventAt = seq => { if (seq === 5) visits++; return x.events[seq]; };
  for (let i = 0; i < 5; i++) {
    const request = structuredClone(x.messages);
    assert.equal(compactPrefixMessages(x.session, request)[1], request[5]);
  }
  assert.equal(visits, 1);
  const other = { ...x.session };
  compactPrefixMessages(other, x.messages);
  assert.equal(visits, 2);
  replace();
  x.events[5] = { type: "user/message", data: message("agent-instructions") };
  assert.equal(compactPrefixMessages(x.session, x.messages), x.messages);
  assert.equal(visits, 3);
});

test("a changed catalog stays after the summary, but identical entries may get a new host banner", () => {
  const x = fixture();
  x.events[3].data.content = text("unexplained rewrite");
  assert.deepEqual(compactPrefixMessages(x.session, x.messages).slice(0, 3), [x.head, x.rules, x.checkpoint]);
  delete x.events[3].data.source.update;
  assert.deepEqual(compactPrefixMessages(x.session, x.messages).slice(0, 3), [x.head, x.rules, x.checkpoint]);
  x.events[3].data.content = text("first catalog\n<available_skills>\ntranslate\n</available_skills>\nhelp");
  x.catalog.content = text("catalog update\n<available_skills>\ntranslate\n</available_skills>\nhelp");
  const firstThree = () => compactPrefixMessages(x.session, x.messages).slice(0, 3);
  const rawCatalog = [x.head, x.rules, x.checkpoint];
  assert.deepEqual(firstThree(), rawCatalog);
  const old = x.events[3].data;
  const native = (title, hint) => text([
    "<system-reminder>", title, "", "<available_skills>", "- `translate`: Translate &amp; &lt;name&gt;",
    "</available_skills>", "", hint,
    "A user may also invoke a skill directly; its <skill_content> block then appears in this conversation. Follow it, and do not call the `skill` tool again for that skill.",
    "</system-reminder>",
  ].join("\n"));
  old.source.entries[0].description = x.catalog.source.entries[0].description = "Translate & <name>";
  old.content = native("A skill is a reusable set of task-specific instructions. The following skills are available in this session:",
    "If the user names a skill, or the task clearly matches a skill's description, call the `skill` tool with the exact skill name before taking task actions. Load all applicable skills, then follow their full instructions. This catalog contains summaries only; do not infer or follow a skill's instructions until it has been loaded.");
  x.catalog.content = native("The available skill catalog changed. This complete catalog replaces every earlier available-skills list in this session:",
    "Use only names in this replacement catalog. If the user names a listed skill, or the task clearly matches its description, call the `skill` tool with the exact name before acting.");
  assert.deepEqual(compactPrefixMessages(x.session, x.messages).slice(0, 4), [x.head, x.rules, x.catalog, x.checkpoint]);
  for (const entry of [old, x.catalog]) {
    const saved = entry.content, body = saved[0].text;
    for (const forged of ["added\n" + body, body + "\nadded", body.replace("<available_skills>", "<available_skills>\nadded"),
      body.replace("skill_content", "other"), body.replace("Translate", "Rewrite")]) {
      entry.content = text(forged);
      assert.deepEqual(firstThree(), rawCatalog);
    }
    entry.content = [{ ...saved[0], extra: "only for this request" }];
    assert.deepEqual(firstThree(), rawCatalog);
    entry.content = saved;
  }
  x.events[3].data.source.entries[0].description = "previous description";
  const projected = compactPrefixMessages(x.session, x.messages);
  assert.deepEqual(projected.slice(0, 3), [x.head, x.rules, x.checkpoint]);
  assert.equal(projected.at(-2), x.catalog);
});

test("a verified local fold is a boundary, not a new admission or an instruction", () => {
  for (const kind of ["spine-fold", "spine-checkpoint"]) {
    for (const retained of [false, true]) {
      const x = fixture();
      const fold = message(kind, { compactionId: "fold-id" });
      const seqs = retained ? [14, 16] : [33];
      const start = seqs[0], end = seqs.at(-1);
      x.events[38] = { type: "compaction/prune", data: { shadowedRange: { start, end }, shadowedSeqs: seqs } };
      x.events[39] = { type: "user/message", data: fold, sourceEventSeqs: [38, ...seqs],
        surfaceOp: { op: "replace", startSeq: start, endSeq: end } };
      const index = retained ? 2 : x.messages.length;
      x.messages.splice(index, retained ? 2 : 0, fold);
      x.session.surface.nodes.splice(index, retained ? 2 : 0, 39);
      const expected = [x.head, x.rules, x.catalog, x.checkpoint,
        ...x.messages.slice(2).filter(m => m !== x.rules && m !== x.catalog)];
      assert.deepEqual(compactPrefixMessages(x.session, x.messages), expected);
      const window = x.messages.slice(0, -1);
      assert.deepEqual(compactPrefixMessages(x.session, window), expected.slice(0, -1));
      x.events[39].sourceEventSeqs[1] = 99;
      assert.equal(compactPrefixMessages(x.session, x.messages), x.messages);
      x.events[39].sourceEventSeqs[1] = start;
      x.events[38].data.shadowedRange.end = 28;
      assert.equal(compactPrefixMessages(x.session, x.messages), x.messages);
    }
  }
});

test("a short selection must not promote part of a rejected admission or cross a reset", () => {
  for (const edit of [
    x => { x.time.source.kind = "unknown"; },
    x => { x.messages.push(message("reply", {}, "assistant"), message("compact-checkpoint")); x.session.surface.nodes.push(35, 41); },
    x => { x.messages.push(message("later", {}, "developer")); x.session.surface.nodes.push(34); },
  ]) {
    const x = fixture();
    edit(x);
    const selected = x.messages.slice(0, 7);
    assert.equal(compactPrefixMessages(x.session, x.messages), x.messages);
    assert.equal(compactPrefixMessages(x.session, selected), selected);
  }
});

test("leave first steps, retained injections, mismatched events and unknown shapes alone", () => {
  for (const edit of [
    x => { x.checkpoint.source.kind = "user"; },
    x => { x.checkpoint.source.kind = "spine-checkpoint"; },
    x => { x.head.id = x.checkpoint.id; },
    x => { x.events[26].data.message = { ...x.head, content: text("changed system") }; },
    x => { x.events[19].data.compactionId = "other"; },
    x => { x.events[20].surfaceOp = "append"; },
    x => { x.session.inheritedEventCount = 22; },
    x => { x.session.surface.nodes[5] = 15; },
    x => { x.session.surface.nodes[6] = 37; },
    x => { x.events[28].data = { ...x.rules, content: text("different") }; },
    x => { x.task.source = { kind: "agent-message", form: "relay" }; },
    x => { x.rules.source.baseline = false; },
    x => { x.rules.source.changes[0].action = "remove"; },
    x => { x.rules.content.push(...text("incremental context")); },
    x => { x.rules.id = x.catalog.id; },
    x => { x.runtime.source = x.rules.source; },
    x => { x.runtime.source.kind = "plugin"; },
    x => { x.time.source.sections = [{}]; },
    x => { x.call.source = x.rules.source; },
    x => { x.result.role = "developer"; },
    x => { x.session.eventAt = () => { throw Error("unavailable"); }; },
  ]) {
    const x = fixture();
    edit(x);
    assert.equal(compactPrefixMessages(x.session, x.messages), x.messages, String(edit));
  }
});

test("Windows cold write visibility follows the newest queued receipt, even when an earlier save fails",
  { skip: process.platform !== "win32" }, async t => {
    const { mkdtempSync, rmdirSync } = await import("node:fs");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const { readRecord, savePrefixRecord } = await import("../penro-session-file.js");
    const dir = mkdtempSync(join(tmpdir(), "prefix-queue-"));
    const previous = process.env.SPINE_SHADOW_DIR;
    process.env.SPINE_SHADOW_DIR = dir;
    t.after(() => {
      if (previous === undefined) delete process.env.SPINE_SHADOW_DIR;
      else process.env.SPINE_SHADOW_DIR = previous;
      rmdirSync(dir);
    });
    const jobs = [];
    const engine = { writePrefixReceipt(root, key, value) {
      assert.equal(root, dir);
      const job = Promise.withResolvers();
      jobs.push({ ...job, key, value });
      return job.promise;
    } };
    const id = "first", second = "other";
    const older = savePrefixRecord(engine, id, { v: 2, through: 18 });
    const newer = savePrefixRecord(engine, id, { v: 2, order: "" });
    const sibling = savePrefixRecord(engine, second, { v: 2, through: 24 });
    assert.deepEqual(jobs.map(j => j.key), [id, id, second]);
    assert.equal(readRecord(id, true).order, "");
    assert.throws(() => readRecord(id)); // never visible as a controls file
    jobs[0].reject(new Error("failed"));
    await assert.rejects(older, /failed/);
    assert.equal(readRecord(id, true).order, "");
    jobs[1].resolve();
    await newer;
    assert.throws(() => readRecord(id, true));
    assert.equal(readRecord(second, true).through, 24);
    // Rejecting the next post must not erase the first writer's ticket.
    const later = savePrefixRecord(engine, second, { v: 2, through: 25 });
    jobs[3].reject(new Error("post failed"));
    await assert.rejects(later, /post failed/);
    assert.equal(readRecord(second, true).through, 24);
    jobs[2].resolve();
    await sibling;
    assert.throws(() => readRecord(second, true));
  });
