import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ContextChecker,
  ExecutionGuard,
  compilePrompt,
  createInterrupt,
  dispatchTool,
  estimateMessageTokens,
  estimateTokens,
  getMessageText,
  parseJsonObject,
  parseJsonValue,
  toToolDefinitions,
  toToolParameters,
  tool
} from '@zerone-ai/agent-core';
import { makeTool } from './helpers.js';
import { z } from 'zod';

test('ExecutionGuard enforces step and budget limits', () => {
  const unbounded = new ExecutionGuard();
  assert.deepEqual(unbounded.checkStep(Number.MAX_SAFE_INTEGER), { ok: true });
  assert.deepEqual(unbounded.checkBudget({ totalTokens: Number.MAX_SAFE_INTEGER }), { ok: true });
  assert.equal(unbounded.maxTokenBudget, undefined);

  const guard = new ExecutionGuard({ maxSteps: 2, maxTokenBudget: 100 });
  assert.equal(guard.checkStep(2).ok, true);
  assert.match(guard.checkStep(3).reason, /step limit/i);
  assert.equal(guard.checkBudget({ totalTokens: 100 }).ok, true);
  assert.match(guard.checkBudget({ totalTokens: 101 }).reason, /budget ceiling/i);

});

test('ExecutionGuard rejects invalid limits', () => {
  for (const maxSteps of [0, -1, 1.5, Number.MAX_SAFE_INTEGER + 1, Infinity]) {
    assert.throws(() => new ExecutionGuard({ maxSteps }), RangeError);
  }
  for (const maxTokenBudget of [0, -1, NaN, Infinity]) {
    assert.throws(() => new ExecutionGuard({ maxTokenBudget }), RangeError);
  }
});

test('TokenEstimator and message helpers handle empty, English, Arabic, and multimodal content', () => {
  assert.equal(estimateTokens(''), 0);
  assert.ok(estimateTokens('A short sentence.') > 0);
  assert.ok(estimateTokens('مرحبا بالعالم') > 0);

  const multimodal = [
    { type: 'text', text: 'Inspect this image' },
    { type: 'file', data: 'data:image/png;base64,AAA', mediaType: 'image/png' }
  ];
  assert.equal(getMessageText(multimodal), 'Inspect this image\n[Image]');
  assert.ok(estimateMessageTokens({ role: 'user', content: multimodal }, estimateTokens) > 85);
  const commentary = { role: 'assistant', content: [{ type: 'text', text: 'Checking files', providerOptions: { openai: { phase: 'commentary' } } }] };
  assert.ok(estimateMessageTokens(commentary, estimateTokens) > 4);
});

test('ContextChecker handles breakdown, custom estimator, and custom toFunctionDefinition tools', () => {
  const customTool = {
    name: 'custom_only',
    description: 'Custom definition tool',
    inputSchema: z.string(),
    toFunctionDefinition: () => ({ type: 'function', function: { name: 'custom_only', parameters: { type: 'object' } } }),
    execute: async () => ({ content: '', isError: false })
  };

  const checker = new ContextChecker();
  const result = checker.check({
    systemPrompt: 'system prompt',
    tools: [makeTool('search', async () => ({ content: '', isError: false })), customTool],
    messages: [
      { role: 'user', content: 'question' },
      { role: 'assistant', content: [{ type: 'tool-call', toolCallId: 'call_1', toolName: 'search', input: {} }] },
      { role: 'tool', content: [{ type: 'tool-result', toolCallId: 'call_1', toolName: 'search', output: { type: 'text', value: 'tool result' } }] }
    ],
    contextLimit: 1
  });

  assert.equal(result.limit, 1);
  assert.equal(result.percentage, 100);
  assert.ok(result.breakdown.system > 0);
  assert.ok(result.breakdown.messages > 0);
  assert.ok(result.breakdown.tools > 0);
  assert.ok(result.breakdown.toolResults > 0);
  assert.equal(result.used, Object.values(result.breakdown).reduce((sum, value) => sum + value, 0));
});

test('ContextChecker refreshes cached prompts and tool definitions when they change', () => {
  const checker = new ContextChecker();
  const t = makeTool('search', async () => ({ content: '', isError: false }));
  const first = checker.check({ systemPrompt: 'one', tools: [t], contextLimit: 1000 });
  const updated = checker.check({
    systemPrompt: 'a much longer system prompt',
    tools: [{ ...t, description: 'a longer description' }],
    contextLimit: 1000
  });
  assert.ok(updated.breakdown.system > first.breakdown.system);
  assert.ok(updated.breakdown.tools > first.breakdown.tools);
});

test('compilePrompt renders base prompt, escaped skills, memories, and output schema', () => {
  assert.equal(compilePrompt({ basePrompt: 'base', skills: new Map() }), 'base');

  const prompt = compilePrompt({
    basePrompt: 'base',
    skills: new Map([['research', { name: 'research <&>', description: 'Use "sources" & verify' }]]),
    outputSchema: z.object({ answer: z.string() })
  });

  assert.match(prompt, /<available_skills>/);
  assert.match(prompt, /research &lt;&amp;&gt;/);
  assert.match(prompt, /Use &quot;sources&quot; &amp; verify/);
  assert.match(prompt, /<output_format>/);
  assert.match(prompt, /"answer"/);
});

test('tool() factory normalizes return values, defaults input schema, and converts definitions', async () => {
  const ping = tool({
    name: 'ping',
    description: 'Ping',
    execute: () => ({ pong: true })
  });
  const textTool = tool({
    name: 'echo',
    description: 'Echo',
    input: z.object({ text: z.string() }),
    execute: ({ text }) => text
  });
  const emptyTool = tool({
    name: 'noop',
    description: 'No-op',
    execute: () => {}
  });

  assert.deepEqual(await ping.execute({}, { messages: [] }), { content: '{"pong":true}', isError: false });
  assert.deepEqual(await textTool.execute({ text: 'hi' }, { messages: [] }), { content: 'hi', isError: false });
  assert.deepEqual(await emptyTool.execute({}, { messages: [] }), { content: '', isError: false });

  assert.deepEqual(toToolParameters(textTool), {
    $schema: 'https://json-schema.org/draft/2020-12/schema',
    type: 'object',
    properties: { text: { type: 'string' } },
    required: ['text']
  });

  const custom = { type: 'custom' };
  const toolsMap = new Map([
    ['ping', ping],
    ['custom', makeTool('custom', async () => ({ content: '', isError: false }), { toFunctionDefinition: () => custom })]
  ]);
  const defs = toToolDefinitions(toolsMap);
  assert.equal(defs.length, 2);
  assert.deepEqual(defs[1], custom);
});

test('createInterrupt and dispatchTool handle errors and timeouts', async () => {
  const interrupt = createInterrupt('call_1', 'write', { path: 'a.txt' });
  assert.equal(interrupt.id, 'call_1');
  assert.equal(interrupt.reason, 'tool_approval');

  const missing = await dispatchTool(undefined, 'missing', {}, { messages: [] });
  assert.deepEqual(missing, { content: 'Tool "missing" not found.', isError: true });

  const failed = await dispatchTool(
    makeTool('throws', async () => { throw new Error('tool failed'); }),
    'throws',
    {},
    { messages: [] }
  );
  assert.deepEqual(failed, { content: 'tool failed', isError: true });

  const synchronousFailure = await dispatchTool(
    makeTool('sync-throws', () => { throw new Error('sync tool failed'); }),
    'sync-throws',
    {},
    { messages: [] }
  );
  assert.deepEqual(synchronousFailure, { content: 'sync tool failed', isError: true });

  const controller = new AbortController();
  controller.abort();
  let abortedExecution = false;
  const skipped = await dispatchTool(
    makeTool('skipped', () => { abortedExecution = true; }),
    'skipped',
    {},
    { messages: [], signal: controller.signal }
  );
  assert.equal(skipped.isError, true);
  assert.equal(abortedExecution, false);

  const slow = makeTool('slow', () => new Promise(() => {}), { timeoutMs: 25 });
  const timedOut = await dispatchTool(slow, 'slow', {}, { messages: [] });
  assert.equal(timedOut.isError, true);
  assert.match(timedOut.content, /timed out/i);
});

test('parseJsonObject and parseJsonValue handle blank, fences, escapes, and repairs cleanly', () => {
  assert.deepEqual(parseJsonObject(''), { ok: true, value: {} });
  assert.deepEqual(parseJsonObject('   '), { ok: true, value: {} });
  assert.deepEqual(parseJsonObject('```json\n{"a": 1}\n```'), { ok: true, value: { a: 1 } });
  assert.deepEqual(parseJsonObject('{"path": "C:\\\\Users\\\\test", "x": 1,'), {
    ok: true,
    value: { path: 'C:\\Users\\test', x: 1 }
  });
  assert.equal(parseJsonObject('[1, 2]').ok, false);
  assert.equal(parseJsonObject('{{{').ok, false);
  assert.deepEqual(parseJsonValue('```json\n{"ok": true}\n```'), { ok: true });
});
