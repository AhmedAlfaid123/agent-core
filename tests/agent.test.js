import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { z } from 'zod';
import { Agent, tool } from '@zerone-ai/agent-core';
import { assistant, deferred, makeLlm, makeTool, messageText, tempDir, toolCall } from './helpers.js';

const done = content => assistant(content);

test('recovering an interrupted tool batch never repeats its effects', async () => {
  let executions = 0;
  const write = makeTool('write', async () => { executions++; return 'written'; });
  const { llm } = makeLlm(assistant('', [toolCall('c1', 'write')]), done('Finished'));
  const agent = new Agent({ model: 'm', llm, tools: [write] });
  const checkpoints = [];
  await agent.run({ goal: 'Write', onCheckpoint: checkpoint => { checkpoints.push(checkpoint); } });
  const saved = checkpoints.find(checkpoint => checkpoint.phase === 'tools');
  assert.equal(executions, 1);

  const recovered = await agent.recover(JSON.parse(JSON.stringify(saved)), {
    llm: async request => {
      assert.match(messageText(request.messages.at(-1)), /outcome is unknown/);
      return done('Verify the result');
    }
  });
  assert.equal(recovered.status, 'completed');
  assert.equal(executions, 1);
  assert.equal((await agent.recover(checkpoints.at(-1), {})).content, 'Finished');
});

test('a restored approval still requires a decision', async () => {
  let executions = 0;
  const gated = makeTool('write', async () => { executions++; return 'written'; }, { requireApproval: true });
  const { llm } = makeLlm(assistant('', [toolCall('c1', 'write')]), done('Finished'));
  const agent = new Agent({ model: 'm', llm, tools: [gated] });
  let saved;
  await agent.run({ goal: 'Write', onCheckpoint: checkpoint => { saved = checkpoint; } });
  assert.equal(saved.phase, 'approval');
  const session = agent.createSession();
  assert.equal((await session.recover(saved)).status, 'interrupted');
  assert.equal(executions, 0);
  assert.equal((await session.approve()).status, 'completed');
  assert.equal(executions, 1);
});

test('a failed checkpoint prevents tool execution', async () => {
  let executions = 0;
  const write = makeTool('write', async () => { executions++; return 'written'; });
  const { llm } = makeLlm(assistant('', [toolCall('c1', 'write')]));
  const result = await new Agent({ model: 'm', llm, tools: [write] }).run({
    goal: 'Write', onCheckpoint: checkpoint => { if (checkpoint.phase === 'tools') { throw new Error('Disk full'); } }
  });
  assert.equal(result.status, 'failed');
  assert.equal(executions, 0);
});

test('a saved step resumes with completed tool results and its step count', async () => {
  let executions = 0;
  const read = makeTool('read', async () => { executions++; return 'read result'; });
  const { llm } = makeLlm(assistant('', [toolCall('c1', 'read')]), done('Finished'));
  const agent = new Agent({ model: 'm', llm, tools: [read] });
  const checkpoints = [];
  await agent.run({ goal: 'Read', onCheckpoint: checkpoint => { checkpoints.push(checkpoint); } });
  const step = checkpoints.filter(checkpoint => checkpoint.phase === 'step').at(-1);
  const result = await agent.recover(JSON.parse(JSON.stringify(step)), {
    llm: async request => {
      assert.equal(messageText(request.messages.at(-1)), 'read result');
      return done('Resumed');
    }
  });
  assert.equal(result.state.currentStep, 2);
  assert.equal(executions, 1);
});

test('two-line Agent creation and invocation works with function llm and tool()', async () => {
  const lookup = tool({
    name: 'lookup',
    description: 'Lookup item',
    input: z.object({ id: z.number() }),
    execute: ({ id }) => ({ id, status: 'shipped' })
  });
  const { llm } = makeLlm(
    assistant('', [toolCall('c1', 'lookup', { id: 7 })]),
    req => {
      assert.equal(messageText(req.messages.at(-1)), '{"id":7,"status":"shipped"}');
      return done('Order 7 is shipped.');
    }
  );

  const agent = new Agent({ model: 'm', llm: req => llm.call(req), tools: [lookup] });
  const result = await agent.run('Where is order 7?');

  assert.equal(result.status, 'completed');
  assert.equal(result.content, 'Order 7 is shipped.');
});

test('Agent validates limits and registration', () => {
  assert.throws(() => new Agent({ contextLimit: 0 }), /positive finite/);
  assert.throws(() => new Agent({ contextLimit: Infinity }), /positive finite/);
  assert.throws(() => new Agent({ contextCompaction: { triggerRatio: 1 } }), /between 0 and 1/);
  assert.throws(() => new Agent({ contextCompaction: { recentRatio: 0 } }), /between 0 and 1/);

  const t = makeTool('read', async () => ({ content: '', isError: false }));
  const agent = new Agent({ tools: [t] });
  assert.throws(() => agent.registerTool(makeTool('read', async () => ({ content: '', isError: false }))), /already registered/i);
  assert.doesNotThrow(() => agent.registerTool(makeTool('read_skill', async () => ({ content: '', isError: false }))));
  assert.throws(() => new Agent({ tools: [t, makeTool('read', async () => ({ content: '', isError: false }))] }), /already registered/i);
  assert.throws(() => new Agent({ tools: [{ ...t, name: 'text', inputSchema: z.string() }] }), /inputSchema must describe an object/i);
});

test('registering a tool again is idempotent and plugins cannot claim its ownership', async () => {
  const shared = makeTool('shared', async () => ({ content: 'available', isError: false }));
  let definitions;
  const agent = new Agent({
    model: 'm',
    llm: async request => {
      definitions = request.tools;
      return done('still available');
    },
    tools: [shared]
  });

  assert.equal(agent.registerTool(shared), agent);
  assert.throws(() => agent.registerPlugin({ name: 'claim', tools: [shared] }), /already registered/i);
  assert.equal(agent.unregisterPlugin('claim'), false);

  const result = await agent.run('Check available tools');
  assert.equal(result.status, 'completed');
  assert.ok(definitions.some(definition => definition.function.name === 'shared'));
});

test('Agent supports concurrent runs without state collision', async () => {
  const gate1 = deferred();
  const gate2 = deferred();
  let count = 0;

  const agent = new Agent({
    model: 'm',
    llm: async req => {
      const idx = ++count;
      if (idx === 1) { await gate1.promise; }
      if (idx === 2) { await gate2.promise; }
      return done(`Reply for: ${req.messages[0].content}`);
    }
  });

  const p1 = agent.run('First');
  const p2 = agent.run('Second');
  gate2.resolve();
  gate1.resolve();

  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.content, 'Reply for: First');
  assert.equal(r2.content, 'Reply for: Second');
});

test('run appends goal when history is supplied and never mutates caller array', async () => {
  const history = [{ role: 'user', content: 'Earlier question' }, { role: 'assistant', content: 'Earlier answer' }];
  const { llm } = makeLlm(req => {
    assert.deepEqual(req.messages.map(messageText), ['Earlier question', 'Earlier answer', 'New goal']);
    return done('Final answer');
  });

  const result = await new Agent({ model: 'm', llm }).run({ goal: 'New goal', history });

  assert.equal(history.length, 2);
  assert.deepEqual(result.state.messages.map(messageText), ['Earlier question', 'Earlier answer', 'New goal', 'Final answer']);
});

test('run compacts older context, keeps the recent tail raw, and preserves full history', async () => {
  const history = [
    { role: 'user', content: `Old request ${'old detail '.repeat(2500)}` },
    { role: 'assistant', content: `Earlier progress ${'verified result '.repeat(1500)}` },
    { role: 'user', content: 'Latest instruction: keep this exact message.' }
  ];
  const { llm, calls } = makeLlm(
    assistant('Summary of the old request.', [], { promptTokens: 40, completionTokens: 8, totalTokens: 48 }),
    request => {
      assert.match(messageText(request.messages[0]), /Earlier conversation summary/);
      assert.doesNotMatch(request.messages.map(messageText).join('\n'), /Old request/);
      assert.ok(request.messages.some(message => messageText(message) === history[2].content));
      return done('Finished');
    }
  );
  const agent = new Agent({
    contextCompaction: { triggerRatio: 0.5, recentRatio: 0.2, summaryTokens: 500 }
  });

  const result = await agent.run({
    goal: 'Continue the task',
    model: 'm',
    llm,
    history: history.slice(0, 2),
    messages: history,
    contextLimit: 12_000,
    systemPrompt: ''
  });

  assert.equal(result.status, 'completed');
  assert.equal(calls.length, 2);
  assert.equal(calls[0].maxTokens, 500);
  assert.equal(result.state.contextSummary.through, 1);
  assert.deepEqual(result.state.messages.slice(0, history.length), history);
});

test('run keeps tool call and result pairs together during compaction and reuses saved summary', async () => {
  const history = [
    { role: 'user', content: `Old context ${'detail '.repeat(1800)}` },
    {
      role: 'assistant',
      content: [toolCall('read-1', 'read')]
    },
    { role: 'tool', content: [{ type: 'tool-result', toolCallId: 'read-1', toolName: 'read', output: { type: 'text', value: `Tool result ${'result '.repeat(1800)}` } }] },
    { role: 'assistant', content: 'Recent progress.' },
    { role: 'user', content: 'Continue from here.' }
  ];
  const { llm, calls } = makeLlm(
    assistant('The earlier context is summarized.', []),
    request => {
      assert.ok(request.messages.find(m => m.role === 'assistant' && m.content.some(item => item.type === 'tool-call' && item.toolCallId === 'read-1')));
      assert.ok(request.messages.find(m => m.role === 'tool' && m.content.some(item => item.type === 'tool-result' && item.toolCallId === 'read-1')));
      return done('Completed');
    }
  );
  const result = await new Agent({
    contextCompaction: { triggerRatio: 0.25, recentRatio: 0.2, summaryTokens: 500 }
  }).run({
    messages: history,
    model: 'm',
    llm,
    contextLimit: 12_000,
    systemPrompt: ''
  });

  assert.equal(result.status, 'completed');
  assert.equal(calls.length, 2);

  const reused = await new Agent({ model: 'm', llm: makeLlm(done('OK')).llm }).run({
    messages: [
      { role: 'user', content: 'Old 1' },
      { role: 'assistant', content: 'Old 2' },
      { role: 'user', content: 'Recent' }
    ],
    contextSummary: { text: 'Prior summary', through: 2 }
  });
  assert.equal(reused.status, 'completed');

  await assert.rejects(
    new Agent({ model: 'm', llm: makeLlm(done('unreachable')).llm }).run({
      messages: [{ role: 'user', content: 'Only one message.' }],
      contextSummary: { text: 'Stale summary.', through: 2 }
    }),
    /context summary cursor/i
  );
});

test('approval interrupt preserves remaining tool calls, does not mutate passed state, and finishes step cleanly on resume', async () => {
  const events = [];
  const executed = [];
  const writeTool = makeTool('write', async input => {
    executed.push(['write', input]);
    return { content: 'written', isError: false };
  }, { requireApproval: true });
  const followTool = makeTool('follow', async input => {
    executed.push(['follow', input]);
    return { content: 'followed', isError: false };
  });

  const { llm } = makeLlm(
    assistant('', [toolCall('id-1', 'write', { path: 'a.txt' }), toolCall('id-2', 'follow', { ok: true })]),
    req => {
      const toolMsgs = req.messages.filter(m => m.role === 'tool');
      assert.deepEqual(toolMsgs.map(m => [m.content[0].toolCallId, messageText(m)]), [
        ['id-1', 'written'],
        ['id-2', 'followed']
      ]);
      return done('All done');
    }
  );

  const agent = new Agent({
    model: 'm',
    llm,
    tools: [writeTool, followTool],
    hooks: {
      onStepStart: s => events.push(`step_start:${s}`),
      onStepEnd: s => events.push(`step_end:${s}`),
      onInterrupt: i => events.push(`interrupt:${i.id}`)
    }
  });

  const paused = await agent.run('Do both');
  assert.equal(paused.status, 'interrupted');
  assert.equal(paused.interrupt.id, 'id-1');
  assert.equal(paused.state.messages.at(-1).content.filter(part => part.type === 'tool-call').length, 2);
  assert.equal(paused.state.pendingToolCalls.length, 1);

  const snapshotBeforeResume = structuredClone(paused.state);
  const resumed = await agent.resume(paused.state, { approved: true });

  assert.deepEqual(paused.state, snapshotBeforeResume);
  assert.equal(resumed.status, 'completed');
  assert.equal(resumed.content, 'All done');
  assert.deepEqual(executed, [['write', { path: 'a.txt' }], ['follow', { ok: true }]]);
  assert.deepEqual(events, [
    'step_start:1',
    'interrupt:id-1',
    'step_end:1',
    'step_start:2',
    'step_end:2'
  ]);
});

test('onApproval callback resolves HITL inline without breaking the loop', async () => {
  const gated = makeTool('danger', async () => ({ content: 'ran', isError: false }), { requireApproval: true });
  const { llm } = makeLlm(
    assistant('', [toolCall('d1', 'danger')]),
    req => {
      assert.match(messageText(req.messages.at(-1)), /Do not delete/);
      return done('Aborted safely');
    }
  );

  const result = await new Agent({
    model: 'm',
    llm,
    tools: [gated],
    onApproval: async req => ({ approved: false, userFeedback: `Do not delete (${req.toolName})` })
  }).run('Run danger');

  assert.equal(result.status, 'completed');
  assert.equal(result.content, 'Aborted safely');
});

test('invalid tool input and Zod errors return recoverable tool errors to the LLM', async () => {
  const events = [];
  const { llm } = makeLlm(
    assistant('', [toolCall('bad-input', 'search', '{{{')]),
    req => {
      assert.match(messageText(req.messages.at(-1)), /input must be a JSON object/);
      return assistant('', [toolCall('bad-zod', 'search', { q: 123 })]);
    },
    req => {
      assert.match(messageText(req.messages.at(-1)), /Invalid input for tool "search"/);
      return done('Recovered cleanly');
    }
  );

  const search = tool({
    name: 'search',
    description: 'Search',
    input: z.object({ q: z.string() }),
    execute: () => 'ok'
  });

  const result = await new Agent({ model: 'm', llm, tools: [search] }).run({
    goal: 'Search',
    onEvent: event => events.push(event.type)
  });
  assert.equal(result.status, 'completed');
  assert.equal(result.content, 'Recovered cleanly');
  assert.deepEqual(events.filter(type => type === 'tool_call' || type === 'tool_result'), [
    'tool_call', 'tool_result', 'tool_call', 'tool_result'
  ]);
});

test('beforeTool hook can modify input and block execution cleanly', async () => {
  const seen = [];
  const echo = tool({
    name: 'echo',
    description: 'Echo',
    input: z.object({ text: z.string() }),
    execute: ({ text }) => {
      seen.push(text);
      return text;
    }
  });

  const { llm } = makeLlm(
    assistant('', [toolCall('1', 'echo', { text: 'raw' }), toolCall('2', 'echo', { text: 'forbidden' })]),
    req => {
      const results = req.messages.filter(m => m.role === 'tool').map(messageText);
      assert.deepEqual(results, ['sanitized', 'Blocked by policy']);
      return done('Done');
    }
  );

  const result = await new Agent({
    model: 'm',
    llm,
    tools: [echo],
    hooks: {
      beforeTool: (_name, input) => {
        if (input.text === 'forbidden') { return { action: 'block', reason: 'Blocked by policy' }; }
        return { action: 'modify', input: { text: 'sanitized' } };
      }
    }
  }).run('Test hooks');

  assert.equal(result.status, 'completed');
  assert.deepEqual(seen, ['sanitized']);
});

test('parallelToolCalls runs independent tools concurrently and preserves order', async () => {
  const firstStarted = deferred();
  const secondStarted = deferred();
  const releaseFirst = deferred();

  const slow = tool({
    name: 'slow',
    description: 'Slow',
    execute: async () => {
      firstStarted.resolve();
      await releaseFirst.promise;
      return 'first';
    }
  });
  const fast = tool({
    name: 'fast',
    description: 'Fast',
    execute: async () => {
      secondStarted.resolve();
      releaseFirst.resolve();
      return 'second';
    }
  });

  const { llm } = makeLlm(
    assistant('', [toolCall('a', 'slow'), toolCall('b', 'fast')]),
    req => {
      const msgs = req.messages.filter(m => m.role === 'tool');
      assert.deepEqual(msgs.map(m => [m.content[0].toolCallId, messageText(m)]), [['a', 'first'], ['b', 'second']]);
      return done('Parallel done');
    }
  );

  const result = await new Agent({ model: 'm', llm, tools: [slow, fast], parallelToolCalls: true }).run('Go');
  await firstStarted.promise;
  await secondStarted.promise;
  assert.equal(result.status, 'completed');
});

test('parallel cancellation records a result for every prepared tool call', async () => {
  let agent;
  let started = 0;
  const events = [];
  const worker = tool({
    name: 'worker',
    description: 'Worker',
    execute: () => {
      started++;
      if (started === 2) { agent.abort(); }
      return 'finished';
    }
  });
  const { llm } = makeLlm(assistant('', [toolCall('a', 'worker'), toolCall('b', 'worker'), toolCall('c', 'worker')]));
  agent = new Agent({ model: 'm', llm, tools: [worker], parallelToolCalls: 2 });

  const result = await agent.run({ goal: 'Stop after two start', onEvent: event => events.push(event) });
  const resultIds = events.filter(event => event.type === 'tool_result').map(event => event.toolCallId);

  assert.equal(result.status, 'aborted');
  assert.equal(started, 2);
  assert.deepEqual(resultIds.sort(), ['a', 'b', 'c']);
});

test('structured output validates schema and retries once on invalid JSON', async () => {
  const Schema = z.object({ summary: z.string(), score: z.number() });
  const { llm, calls } = makeLlm(
    done('not json at all'),
    done('```json\n{"summary": "All good", "score": 95}\n```')
  );

  const result = await new Agent({ model: 'm', llm, outputSchema: Schema }).run('Evaluate');
  assert.equal(result.status, 'completed');
  assert.deepEqual(result.data, { summary: 'All good', score: 95 });
  assert.equal(calls.length, 2);
});

test('agent.stream() yields ordered events and resolves result', async () => {
  const { llm } = makeLlm(req => {
    req.onUpdate?.({ type: 'text', text: 'Hi ', content: 'Hi ' });
    req.onUpdate?.({ type: 'text', text: 'there', content: 'Hi there' });
    return done('Hi there');
  });

  const stream = new Agent({ model: 'm', llm }).stream('Greet');
  const events = [];
  for await (const ev of stream) {
    events.push(ev.type);
  }
  const final = await stream.result;

  assert.equal(final.content, 'Hi there');
  assert.ok(events.includes('step_start'));
  assert.ok(events.includes('text'));
  assert.ok(events.includes('complete'));
  assert.ok(events.includes('step_end'));
});

test('thought-only steps continue, and text can accompany tools before a final reply', async () => {
  const lookup = makeTool('lookup', async () => ({ content: 'found', isError: false }));
  let calls = 0;
  const llm = async req => {
    calls++;
    if (calls === 1) {
      req.onUpdate?.({ type: 'thought', text: 'Plan ', content: 'Plan ' });
      return assistant('', [{ type: 'reasoning', text: 'Plan ' }]);
    }
    if (calls === 2) {
      assert.equal(req.messages.some(message => message.role === 'assistant' && messageText(message) === '' && !message.content.some(part => part.type === 'tool-call')), false);
      req.onUpdate?.({ type: 'text', text: 'Searching files', content: 'Searching files' });
      req.onUpdate?.({ type: 'text', text: 'I will inspect the matching files.', content: 'I will inspect the matching files.' });
      req.onUpdate?.({ type: 'thought', text: 'Which path?', content: 'Which path?' });
      return {
        message: {
          role: 'assistant',
          content: [
            { type: 'text', text: 'Searching files', providerOptions: { openai: { phase: 'commentary' } } },
            { type: 'text', text: 'I will inspect the matching files.' },
            { type: 'reasoning', text: 'Which path?' },
            toolCall('lookup-1', 'lookup')
          ]
        }
      };
    }
    const assistantMessage = req.messages.find(message => message.role === 'assistant' && message.content.some(call => call.type === 'tool-call' && call.toolCallId === 'lookup-1'));
    assert.deepEqual(assistantMessage.content.map(part => part.type === 'tool-call' ? part.toolName : part.text), [
      'Searching files', 'I will inspect the matching files.', 'Which path?', 'lookup'
    ]);
    req.onUpdate?.({ type: 'text', text: 'Found it.', content: 'Found it.' });
    return done('Found it.');
  };
  const events = [];
  const chunks = [];

  const result = await new Agent({ model: 'm', llm, tools: [lookup] }).run({
    goal: 'Find it',
    onEvent: event => events.push(event.type),
    onUpdate: update => chunks.push(update.type)
  });

  assert.equal(result.status, 'completed');
  assert.equal(calls, 3);
  assert.deepEqual(chunks, ['thought', 'text', 'text', 'thought', 'text', 'complete']);
  assert.ok(events.includes('thought'));
  assert.ok(events.includes('tool_call'));
  assert.ok(events.includes('tool_result'));
  assert.deepEqual(result.state.messages.find(message => message.role === 'assistant' && message.content.some(part => part.type === 'reasoning' && part.text === 'Which path?')).content.map(part => part.type === 'tool-call' ? part.toolName : part.text), [
    'Searching files', 'I will inspect the matching files.', 'Which path?', 'lookup'
  ]);
  assert.equal(result.content, 'Found it.');
});

test('AgentSession manages multi-turn history, approvals, and reset', async () => {
  const risky = makeTool('risky', async () => ({ content: 'executed', isError: false }), { requireApproval: true });
  const { llm } = makeLlm(
    done('Hello Alice!'),
    assistant('', [toolCall('r1', 'risky')]),
    done('Risky task completed.')
  );

  const agent = new Agent({ model: 'm', llm, tools: [risky] });
  const session = agent.createSession();

  const t1 = await session.send('Hi, I am Alice');
  assert.equal(t1.content, 'Hello Alice!');

  const t2 = await session.send('Run risky');
  assert.equal(t2.status, 'interrupted');
  assert.equal(session.getPendingInterrupt().toolName, 'risky');

  const t2Resumed = await session.approve();
  assert.equal(t2Resumed.status, 'completed');
  assert.equal(t2Resumed.content, 'Risky task completed.');
  assert.equal(session.getHistory().length, 6);

  session.reset();
  assert.equal(session.getHistory().length, 0);
});

test('AgentSession preserves turn options and accounts for interrupted usage once', async () => {
  const risky = makeTool('risky', async () => ({ content: 'executed', isError: false }), { requireApproval: true });
  const calls = [];
  const responses = [
    assistant('', [toolCall('session-approval', 'risky')], { promptTokens: 3, completionTokens: 2, totalTokens: 5, cost: 0.1 }),
    assistant('not json', [], { promptTokens: 4, completionTokens: 3, totalTokens: 7, cost: 0.2 }),
    assistant('{"ok":true}', [], { promptTokens: 2, completionTokens: 1, totalTokens: 3, cost: 0.1 })
  ];
  const session = new Agent({
    model: 'm',
    llm: { call: async request => { calls.push(request); return responses.shift(); } },
    tools: [risky]
  }).createSession();
  const outputSchema = z.object({ ok: z.boolean() });

  const paused = await session.send('Do the risky task', {
    systemPrompt: 'Per-turn system prompt',
    outputSchema,
    maxTokens: 47,
    temperature: 0.3
  });
  assert.equal(paused.status, 'interrupted');
  assert.equal(session.getUsage().totalTokens, 5);

  const resumed = await session.approve();

  assert.equal(resumed.status, 'completed');
  assert.deepEqual(resumed.data, { ok: true });
  assert.equal(session.getUsage().totalTokens, 15);
  assert.equal(session.getUsage().cost, 0.4);
  assert.equal(calls.length, 3);
  assert.ok(calls.every(call => call.systemPrompt.includes('Per-turn system prompt')));
  assert.ok(calls.every(call => call.systemPrompt.includes('<output_format>')));
  assert.ok(calls.every(call => call.maxTokens === 47 && call.temperature === 0.3));
});

test('AgentSession rejects overlapping turns and reset while a turn is active', async () => {
  const started = deferred();
  const release = deferred();
  const session = new Agent({
    model: 'm',
    llm: async () => {
      started.resolve();
      await release.promise;
      return done('First answer');
    }
  }).createSession();

  const first = session.send('First question');
  await started.promise;
  await assert.rejects(session.send('Second question'), /already in progress/i);
  assert.throws(() => session.reset(), /turn is in progress/i);

  release.resolve();
  await first;
  assert.deepEqual(session.getHistory().map(messageText), ['First question', 'First answer']);
});

test('approval displays and executes the intercepted validated tool input', async () => {
  let approvedInput;
  let executedInput;
  let calls = 0;
  const write = tool({
    name: 'write',
    description: 'Write a value',
    input: z.object({ value: z.string().min(2) }),
    requireApproval: true,
    execute: input => { executedInput = input.value; return 'written'; }
  });
  const result = await new Agent({
    model: 'm',
    tools: [write],
    hooks: { beforeTool: () => ({ action: 'modify', input: { value: 'final' } }) },
    onApproval: interrupt => { approvedInput = interrupt.toolInput.value; return true; },
    llm: async () => calls++ === 0
      ? assistant('', [toolCall('approved-write', 'write', { value: 'original' })])
      : done('Done')
  }).run('Write it');

  assert.equal(result.status, 'completed');
  assert.equal(approvedInput, 'final');
  assert.equal(executedInput, approvedInput);
});

test('beforeTool changes are schema-validated before approval', async () => {
  let approvals = 0;
  let executions = 0;
  const { llm, calls } = makeLlm(
    assistant('', [toolCall('invalid-change', 'write', { value: 'original' })]),
    request => {
      assert.match(messageText(request.messages.at(-1)), /Invalid input for tool "write"/);
      return done('Handled');
    }
  );
  const write = tool({
    name: 'write',
    description: 'Write a value',
    input: z.object({ value: z.string().min(2) }),
    requireApproval: true,
    execute: () => { executions++; return 'written'; }
  });

  const result = await new Agent({
    model: 'm',
    llm,
    tools: [write],
    hooks: { beforeTool: () => ({ action: 'modify', input: { value: 'x' } }) },
    onApproval: () => { approvals++; return true; }
  }).run('Write it');

  assert.equal(result.status, 'completed');
  assert.equal(calls.length, 2);
  assert.equal(approvals, 0);
  assert.equal(executions, 0);
});

test('agent.asTool() enables multi-agent delegation and signal propagation', async () => {
  const subAgent = new Agent({
    name: 'researcher',
    model: 'sub-m',
    llm: async req => done(`Researched: ${req.messages[0].content}`)
  });

  const { llm } = makeLlm(
    assistant('', [toolCall('sub-1', 'researcher', { goal: 'Check topic X' })]),
    req => {
      assert.equal(messageText(req.messages.at(-1)), 'Researched: Check topic X');
      return done('Lead report ready.');
    }
  );

  const lead = new Agent({ model: 'lead-m', llm, tools: [subAgent.asTool()] });
  const res = await lead.run('Prepare report on X');
  assert.equal(res.status, 'completed');
  assert.equal(res.content, 'Lead report ready.');
});

test('application skill tool reads lazy-loaded skills and inline resources', async t => {
  const root = await tempDir(t);
  const skillDir = join(root, 'math');
  await mkdir(skillDir, { recursive: true });
  await writeFile(join(skillDir, 'SKILL.md'), '---\nname: math\ndescription: Exact arithmetic\n---\n\nAlways compute exactly.', 'utf8');

  const { llm, calls } = makeLlm(
    assistant('', [toolCall('s1', 'read_skill', { skillName: 'math' })]),
    assistant('', [toolCall('s2', 'read_skill', { skillName: 'inline', path: 'ref.txt' })]),
    req => {
      const results = req.messages.filter(m => m.role === 'tool').map(messageText);
      assert.match(results[0], /Always compute exactly/);
      assert.match(results[1], /Inline ref data/);
      return done('42');
    }
  );

  const agent = new Agent({
    model: 'm',
    llm,
    skillsDir: root,
    skills: [{ name: 'inline', description: 'Inline skill', instructions: 'Body', resources: { 'ref.txt': 'Inline ref data' } }]
  });
  agent.registerTool(tool({
    name: 'read_skill',
    description: 'Read skill instructions or a resource.',
    input: z.object({ skillName: z.string(), path: z.string().optional() }),
    execute: ({ skillName, path }) => agent.readSkill(skillName, path)
  }));
  const res = await agent.run('Compute');

  assert.equal(res.content, '42');
  assert.match(calls[0].systemPrompt, /Exact arithmetic/);
  assert.doesNotMatch(calls[0].systemPrompt, /Always compute exactly/);
});

test('maxSteps stops cleanly without overshooting currentStep and allows completing an interrupted step', async () => {
  const gated = makeTool('write', async () => ({ content: 'ok', isError: false }), { requireApproval: true });
  const { llm, calls } = makeLlm(
    assistant('', [toolCall('w1', 'write')]),
    done('must not be called')
  );

  const agent = new Agent({ model: 'm', llm, tools: [gated], limits: { maxSteps: 1 } });
  const paused = await agent.run('Write once');
  assert.equal(paused.status, 'interrupted');
  assert.equal(paused.state.currentStep, 1);

  const resumed = await agent.resume(paused.state, { approved: true });
  assert.equal(resumed.status, 'failed');
  assert.match(resumed.content, /step limit/i);
  assert.equal(resumed.state.currentStep, 1);
  assert.equal(calls.length, 1);
  assert.ok(resumed.state.messages.some(m => m.role === 'tool' && messageText(m) === 'ok'));
});

test('cancellation aborts pre-aborted runs, in-flight calls, and beforeTool hooks cleanly', async () => {
  const controller = new AbortController();
  controller.abort();
  const { llm: neverCalled, calls } = makeLlm(done('unreachable'));
  const preAborted = await new Agent({ model: 'm', llm: neverCalled }).run({ goal: 'x', signal: controller.signal });
  assert.equal(preAborted.status, 'aborted');
  assert.equal(calls.length, 0);

  let executions = 0;
  let agent;
  agent = new Agent({
    model: 'm',
    llm: makeLlm(assistant('', [toolCall('1', 'w'), toolCall('2', 'w')])).llm,
    tools: [makeTool('w', async () => { executions++; return { content: 'ok', isError: false }; })],
    hooks: { beforeTool: () => agent.abort() }
  });
  const abortedInHook = await agent.run('abort');
  assert.equal(abortedInHook.status, 'aborted');
  assert.equal(executions, 0);
  const toolMessages = abortedInHook.state.messages.filter(m => m.role === 'tool');
  assert.equal(toolMessages.length, 2);
});

test('ensureReady recovers when transient skillsDir failure is resolved before retry', async t => {
  const root = await tempDir(t);
  const missingDir = join(root, 'skills');
  const agent = new Agent({ model: 'm', llm: async () => done('ok'), skillsDir: missingDir });

  await assert.rejects(agent.run('first'));

  await mkdir(join(missingDir, 'alpha'), { recursive: true });
  await writeFile(join(missingDir, 'alpha', 'SKILL.md'), '---\nname: alpha\ndescription: Alpha skill\n---\n\nUse alpha.', 'utf8');

  let seenPrompt = '';
  const retry = await agent.run({
    goal: 'second',
    llm: async req => {
      seenPrompt = req.systemPrompt;
      return done('recovered');
    }
  });

  assert.equal(retry.status, 'completed');
  assert.match(seenPrompt, /alpha/);
});

test('agent.stream() aborts underlying run on early consumer break', async () => {
  let observedAbort = false;
  const started = deferred();
  const slow = makeTool('slow', async (_input, ctx) => {
    started.resolve();
    await new Promise(resolve => {
      if (ctx.signal?.aborted) { observedAbort = true; resolve(); return; }
      ctx.signal?.addEventListener('abort', () => { observedAbort = true; resolve(); }, { once: true });
    });
    return { content: 'stopped', isError: true };
  });

  const stream = new Agent({
    model: 'm',
    llm: makeLlm(assistant('', [toolCall('s1', 'slow')]), done('unreachable')).llm,
    tools: [slow]
  }).stream('Start');

  for await (const event of stream) {
    if (event.type === 'tool_start') {
      await started.promise;
      break;
    }
  }

  const final = await stream.result;
  assert.equal(final.status, 'aborted');
  assert.equal(observedAbort, true);
});

test('approval rejections emit tool_result and afterTool symmetrically in onApproval and resume paths', async () => {
  const gated = makeTool('danger', async () => ({ content: 'ran', isError: false }), { requireApproval: true });

  const inlineEvents = [];
  const inlineAfter = [];
  const inlineAgent = new Agent({
    model: 'm',
    llm: makeLlm(assistant('', [toolCall('d1', 'danger')]), done('inline done')).llm,
    tools: [gated]
  });
  await inlineAgent.run({
    goal: 'Run',
    onApproval: () => ({ approved: false, userFeedback: 'Blocked inline' }),
    hooks: { afterTool: (name, res, id) => { inlineAfter.push({ name, id, res }); } },
    onEvent: e => { inlineEvents.push(e); }
  });
  assert.ok(inlineEvents.some(e => e.type === 'tool_result' && e.toolCallId === 'd1' && e.result.isError && /Blocked inline/.test(e.result.content)));
  assert.equal(inlineAfter.length, 1);
  assert.match(inlineAfter[0].res.content, /Blocked inline/);

  const pauseAgent = new Agent({
    model: 'm',
    llm: makeLlm(assistant('', [toolCall('d1', 'danger')]), done('resume done')).llm,
    tools: [gated]
  });
  const paused = await pauseAgent.run('Pause');
  assert.equal(paused.status, 'interrupted');
  const resumeEvents = [];
  const resumeAfter = [];
  const resumed = await pauseAgent.resume(paused.state, {
    approved: false,
    userFeedback: 'Blocked on resume',
    hooks: { afterTool: (name, res, id) => { resumeAfter.push({ name, id, res }); } },
    onEvent: e => { resumeEvents.push(e); }
  });
  assert.equal(resumed.status, 'completed');
  assert.ok(resumeEvents.some(e => e.type === 'tool_result' && e.toolCallId === 'd1' && e.result.isError && /Blocked on resume/.test(e.result.content)));
  assert.equal(resumeAfter.length, 1);
  assert.match(resumeAfter[0].res.content, /Blocked on resume/);
});

test('unregisterPlugin removes tools, skills, and hookable listeners while keeping per-run hooks isolated', async () => {
  const seen = [];
  const pTool = tool({ name: 'p_tool', description: 'Plugin tool', execute: () => 'ok' });
  const agent = new Agent({
    model: 'm',
    llm: makeLlm(done('first'), req => {
      assert.equal(req.tools, undefined);
      assert.doesNotMatch(req.systemPrompt, /plugin_skill/);
      return done('second');
    }).llm,
    plugins: [{
      name: 'demo',
      skills: [{ name: 'plugin_skill', description: 'Desc', instructions: 'Body' }],
      tools: [pTool],
      hooks: { onStepStart: step => { seen.push(`plugin:${step}`); } }
    }]
  });

  await agent.run({
    goal: 'Run 1',
    hooks: { onStepStart: step => { seen.push(`run1:${step}`); } }
  });
  assert.equal(agent.unregisterPlugin('demo'), true);
  assert.equal(agent.unregisterPlugin('demo'), false);

  await agent.run('Run 2');
  assert.deepEqual(seen, ['plugin:1', 'run1:1']);
});

test('AgentSession.stream() commits state before iteration exits and tolerates unused result rejection', async () => {
  const session = new Agent({
    model: 'm',
    llm: async req => done(`Reply: ${req.messages.at(-1).content}`)
  }).createSession();

  for await (const _ev of session.stream('First')) {}
  const second = await session.send('Second');
  assert.equal(second.content, 'Reply: Second');
  assert.equal(session.getHistory().length, 4);

  const failingSession = new Agent({ model: 'm' }).createSession();
  await assert.rejects(async () => {
    for await (const _ev of failingSession.stream('Will fail')) {}
  }, /LLM caller/i);
  const recovered = await failingSession.send('Recovered', { llm: async () => done('ok') });
  assert.equal(recovered.content, 'ok');
});

test('flushes streamed events before reporting an LLM failure', async () => {
  const entered = deferred();
  const release = deferred();
  const events = [];
  const agent = new Agent({
    model: 'm',
    llm: async req => {
      req.onUpdate({ type: 'text', text: 'partial' });
      req.onToolInput?.('draft1', 'read', { path: 'a' });
      throw new Error('provider failed');
    }
  });

  const running = agent.run({
    goal: 'Go',
    onEvent: async event => {
      if (event.type === 'text') { entered.resolve(); await release.promise; }
      events.push(event.type);
    }
  });
  await entered.promise;
  release.resolve();
  const result = await running;

  assert.equal(result.status, 'failed');
  assert.deepEqual(events.slice(-3), ['text', 'tool_input', 'error']);
});

test('aborts during onApproval and resumeStep emit symmetric tool_result and afterTool', async () => {
  const gated = makeTool('danger', async () => ({ content: 'ran', isError: false }), { requireApproval: true });
  const later = makeTool('later', async () => ({ content: 'ran', isError: false }));

  const inlineController = new AbortController();
  const inlineEvents = [];
  const inlineAfter = [];
  const inlineRes = await new Agent({
    model: 'm',
    llm: makeLlm(assistant('', [toolCall('d1', 'danger'), toolCall('l1', 'later')])).llm,
    tools: [gated, later],
    onApproval: () => { inlineController.abort(); return false; },
    hooks: { afterTool: (_n, res, id) => inlineAfter.push({ id, res }) }
  }).run({ goal: 'Go', signal: inlineController.signal, onEvent: e => inlineEvents.push(e) });

  assert.equal(inlineRes.status, 'aborted');
  assert.deepEqual(inlineEvents.filter(event => event.type === 'tool_result').map(event => event.toolCallId), ['d1', 'l1']);
  assert.deepEqual(inlineAfter.map(item => item.id), ['d1', 'l1']);

  const pauseAgent = new Agent({
    model: 'm',
    llm: makeLlm(assistant('', [toolCall('d2', 'danger'), toolCall('l2', 'later')])).llm,
    tools: [gated, later]
  });
  const paused = await pauseAgent.run('Pause');
  const resumeController = new AbortController();
  resumeController.abort();
  const resumeEvents = [];
  const resumeAfter = [];
  const resumed = await pauseAgent.resume(paused.state, {
    approved: true,
    signal: resumeController.signal,
    hooks: { afterTool: (_n, res, id) => resumeAfter.push({ id, res }) },
    onEvent: e => resumeEvents.push(e)
  });

  assert.equal(resumed.status, 'aborted');
  assert.deepEqual(resumeEvents.filter(event => event.type === 'tool_result').map(event => event.toolCallId), ['d2', 'l2']);
  assert.deepEqual(resumeAfter.map(item => item.id), ['d2', 'l2']);
});

test('asTool() aggregates sub-agent token usage into parent and compilePrompt errors become failed runs', async () => {
  const worker = new Agent({
    name: 'worker',
    model: 'sub-m',
    llm: async () => (assistant('sub-done', [], { promptTokens: 10, completionTokens: 5, totalTokens: 15, cost: 0.2 }))
  });
  const lead = new Agent({
    model: 'lead-m',
    tools: [worker.asTool()],
    llm: makeLlm(
      assistant('', [toolCall('w1', 'worker', { goal: 'Work' })], { promptTokens: 4, completionTokens: 2, totalTokens: 6, cost: 0.1 }),
      assistant('all-done', [], { promptTokens: 3, completionTokens: 1, totalTokens: 4, cost: 0.05 })
    ).llm
  });
  const res = await lead.run('Delegate');
  assert.equal(res.state.usage.totalTokens, 25);
  assert.ok(Math.abs((res.state.usage.cost ?? 0) - 0.35) < 1e-9);

  const badEvents = [];
  const failed = await new Agent({ model: 'm', llm: async () => done('x') }).run({
    goal: 'bad schema',
    outputSchema: z.string().transform(s => s.trim()),
    onEvent: e => badEvents.push(e.type)
  });
  assert.equal(failed.status, 'failed');
  assert.ok(badEvents.includes('error'));
});

test('asTool() inherits parent llm, model, and onApproval while allowing overrides', async () => {
  const modelsSeen = [];
  const approvalsSeen = [];
  const gated = makeTool('write', async () => ({ content: 'ok', isError: false }), { requireApproval: true });

  const worker = new Agent({ name: 'worker', tools: [gated] });
  const specialized = new Agent({ name: 'specialist' });

  const { llm } = makeLlm(
    assistant('', [
        toolCall('c1', 'worker', { goal: 'Write' }),
        toolCall('c2', 'specialist', { goal: 'Review' })
      ]),
    req => { modelsSeen.push(req.model); return assistant('', [toolCall('w1', 'write')]); },
    req => { modelsSeen.push(req.model); return done('wrote'); },
    req => { modelsSeen.push(req.model); return done('reviewed'); },
    req => { modelsSeen.push(req.model); return done('parent finished'); }
  );

  const lead = new Agent({
    model: 'lead-model',
    llm,
    onApproval: req => { approvalsSeen.push(req.toolName); return true; },
    tools: [worker.asTool(), specialized.asTool({ model: 'fast-model' })]
  });

  const res = await lead.run('Coordinate');
  assert.equal(res.status, 'completed');
  assert.deepEqual(approvalsSeen, ['write']);
  assert.deepEqual(modelsSeen, ['lead-model', 'lead-model', 'fast-model', 'lead-model']);
});

test('parallelToolCalls batches non-gated calls concurrently while pausing on gated calls in order', async () => {
  const order = [];
  const firstStarted = deferred();
  const secondStarted = deferred();
  const releaseFirst = deferred();

  const slow = tool({
    name: 'slow',
    description: 'Slow',
    execute: async () => {
      firstStarted.resolve();
      await releaseFirst.promise;
      order.push('slow');
      return '1';
    }
  });
  const fast = tool({
    name: 'fast',
    description: 'Fast',
    execute: async () => {
      secondStarted.resolve();
      releaseFirst.resolve();
      order.push('fast');
      return '2';
    }
  });
  const gated = makeTool('write', async () => { order.push('write'); return { content: '3', isError: false }; }, { requireApproval: true });

  const { llm } = makeLlm(
    assistant('', [toolCall('a', 'slow'), toolCall('b', 'fast'), toolCall('c', 'write'), toolCall('d', 'fast')]),
    done('done')
  );

  const agent = new Agent({ model: 'm', llm, tools: [slow, fast, gated], parallelToolCalls: true });
  const paused = await agent.run('Mixed batch');
  await firstStarted.promise;
  await secondStarted.promise;

  assert.equal(paused.status, 'interrupted');
  assert.equal(paused.interrupt.toolName, 'write');
  assert.equal(paused.state.pendingToolCalls.length, 1);

  const resumed = await agent.resume(paused.state, { approved: true });
  assert.equal(resumed.status, 'completed');
  assert.equal(order.at(-2), 'write');
  assert.equal(order.at(-1), 'fast');
});
