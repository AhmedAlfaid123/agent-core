import assert from 'node:assert/strict';
import test from 'node:test';
import { Agent, InMemoryStore, tool } from '@zerone-ai/agent-core';
import { assistant, makeLlm, toolCall } from './helpers.js';

test('memory is saved after a completed run and loaded into the next run with memory: true', async () => {
  const { llm, calls } = makeLlm(
    request => {
      assert.match(request.systemPrompt, /<saved_memory>/);
      assert.doesNotMatch(request.systemPrompt, /Prefers concise answers/);
      return assistant('I will keep that in mind.', [], { promptTokens: 5, completionTokens: 3, totalTokens: 8 });
    },
    assistant('```json\n' + JSON.stringify({
        save: [{
          scope: 'default',
          kind: 'preference',
          key: 'answer-style',
          value: 'Prefers concise answers.',
          evidence: 'I prefer concise answers.'
        }],
        forget: []
      }) + '\n```', [], { promptTokens: 7, completionTokens: 2, totalTokens: 9 }),
    request => {
      assert.match(request.systemPrompt, /Prefers concise answers/);
      return assistant('Understood.', []);
    },
    assistant(JSON.stringify({ save: [], forget: [] }), [])
  );

  const agent = new Agent({ model: 'test-model', llm, memory: true });
  const first = await agent.run('I prefer concise answers.');

  assert.equal(first.status, 'completed');
  assert.equal(first.state.usage.totalTokens, 17);

  const second = await agent.run('Answer my next question.');
  assert.equal(second.status, 'completed');
  assert.equal(calls.length, 4);
});

test('resume loads memory into a fresh agent', async () => {
  const store = new InMemoryStore();
  await store.update('user', {
    save: [{
      kind: 'preference',
      key: 'answer-style',
      value: 'Prefers concise answers.',
      evidence: 'I prefer concise answers.',
      updatedAt: Date.now()
    }],
    forget: []
  });

  const { llm, calls } = makeLlm(
    request => {
      assert.match(request.systemPrompt, /Prefers concise answers/);
      return assistant('Understood.', []);
    },
    assistant(JSON.stringify({ save: [], forget: [] }), [])
  );

  const state = {
    id: 'run',
    status: 'interrupted',
    currentStep: 1,
    contextLimit: 128_000,
    goal: 'Continue',
    model: 'test-model',
    messages: [
      { role: 'user', content: 'Continue.' },
      {
        role: 'assistant',
        content: [toolCall('write-id', 'write')]
      }
    ],
    usage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 },
    pendingInterrupt: {
      id: 'write-id',
      reason: 'tool_approval',
      toolName: 'write',
      toolInput: {},
      message: 'Approval',
      timestamp: Date.now()
    },
    createdAt: Date.now(),
    updatedAt: Date.now()
  };

  const agent = new Agent({
    memory: { store, scopes: [{ id: 'user', description: 'User preferences', kinds: ['preference'] }] }
  });
  const result = await agent.resume(state, { approved: false, llm });

  assert.equal(result.status, 'completed');
  assert.equal(calls.length, 2);
});

test('memory extraction is skipped when remaining token budget cannot fit it', async () => {
  const { llm, calls } = makeLlm(assistant('Done.', [], { promptTokens: 3, completionTokens: 2, totalTokens: 5 }));

  const result = await new Agent({
    model: 'test-model',
    llm,
    memory: true,
    limits: { maxTokenBudget: 5 }
  }).run('Finish.');

  assert.equal(result.status, 'completed');
  assert.equal(result.state.usage.totalTokens, 5);
  assert.equal(calls.length, 1);
});

test('memory extraction usage or failure never turns a completed run into failed', async () => {
  const { llm, calls } = makeLlm(
    assistant('Done.', [], { promptTokens: 3, completionTokens: 2, totalTokens: 5 }),
    assistant(JSON.stringify({ save: [], forget: [] }), [], { promptTokens: 1000, completionTokens: 2, totalTokens: 1002 })
  );

  const result = await new Agent({
    model: 'test-model',
    llm,
    memory: true,
    limits: { maxTokenBudget: 1000 }
  }).run('Finish.');

  assert.equal(result.status, 'completed');
  assert.equal(result.content, 'Done.');
  assert.equal(result.state.usage.totalTokens, 1007);
  assert.equal(calls.length, 2);
});

test('memory extraction still runs when tool observations exceed 1200 input tokens', async () => {
  const store = new InMemoryStore();
  const payload = Array.from({ length: 450 }, (_, i) => `sym_${i * 7919}`).join(' ').slice(0, 1200);
  const read = tool({ name: 'read', description: 'Read chunk', execute: () => payload });
  let step = 0;

  const agent = new Agent({
    model: 'test-model',
    tools: [read],
    memory: { store },
    llm: async () => {
      step++;
      if (step === 1) {
        return assistant('', Array.from({ length: 5 }, (_, i) => toolCall(`c${i}`, 'read')));
      }
      if (step === 2) { return assistant('Done.', []); }
      return assistant(JSON.stringify({
          save: [{ scope: 'default', kind: 'fact', key: 'note', value: 'Remember xyz', evidence: 'Remember xyz.' }],
          forget: []
        }), []);
    }
  });

  const result = await agent.run('Remember xyz.');
  assert.equal(result.status, 'completed');
  assert.equal(step, 3);
  const saved = await store.read('default');
  assert.equal(saved.length, 1);
  assert.equal(saved[0].value, 'Remember xyz');
});
