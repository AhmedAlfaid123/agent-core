import assert from 'node:assert/strict';
import http from 'node:http';
import test from 'node:test';
import { z } from 'zod';
import { MockLanguageModelV4 } from 'ai/test';
import { Agent, tool } from '@zerone-ai/agent-core';
import { fromAI } from '@zerone-ai/agent-core/ai-sdk';
import { createOpenAI } from '@ai-sdk/openai';
import { APICallError } from 'ai';

async function startMockProvider(t, handler) {
  const requests = [];
  const server = http.createServer(async (req, res) => {
    let raw = '';
    for await (const chunk of req) { raw += chunk; }
    const body = raw ? JSON.parse(raw) : {};
    requests.push(body);
    handler(body, res, requests.length);
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  return { baseURL: `http://127.0.0.1:${server.address().port}`, requests };
}

function sendSse(res, events) {
  res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
  for (const event of events) {
    res.write(`data: ${JSON.stringify(event)}\n\n`);
  }
  res.write('data: [DONE]\n\n');
  res.end();
}

function responseText(id, index, text, phase) {
  const item = { type: 'message', id, role: 'assistant', status: 'completed', content: [{ type: 'output_text', text, annotations: [] }] };
  if (phase) { item.phase = phase; }
  return [
    { type: 'response.output_item.added', output_index: index, item: { type: 'message', id, phase } },
    { type: 'response.output_text.delta', item_id: id, output_index: index, delta: text },
    { type: 'response.output_item.done', output_index: index, item }
  ];
}

function responseDone(id, usage, output) {
  return {
    type: 'response.completed',
    response: {
      id,
      status: 'completed',
      output,
      usage: {
        input_tokens: usage.input,
        output_tokens: usage.output,
        total_tokens: usage.input + usage.output,
        input_tokens_details: { cached_tokens: 0 },
        output_tokens_details: { reasoning_tokens: 0 },
        cost: usage.cost
      }
    }
  };
}

test('fromAI adapts OpenRouter models with streaming, tools, multimodal parts, and cost', async t => {
  const { baseURL, requests } = await startMockProvider(t, (_body, res, turn) => {
    if (turn === 1) {
      const tool = { type: 'function_call', id: 'fc1', call_id: 'call_1', name: 'lookup', arguments: '{"q":"ship"}', status: 'completed' };
      sendSse(res, [
        ...responseText('msg1', 0, 'Checking ', 'commentary'),
        { type: 'response.output_item.added', output_index: 1, item: { ...tool, arguments: '' } },
        { type: 'response.function_call_arguments.delta', item_id: 'fc1', output_index: 1, delta: '{"q":"ship"}' },
        { type: 'response.function_call_arguments.done', item_id: 'fc1', output_index: 1, arguments: '{"q":"ship"}' },
        { type: 'response.output_item.done', output_index: 1, item: tool },
        {
          ...responseDone('r1', { input: 10, output: 5, cost: 0.01 }, [
            { type: 'message', id: 'msg1', role: 'assistant', status: 'completed', phase: 'commentary', content: [{ type: 'output_text', text: 'Checking ', annotations: [] }] },
            tool
          ])
        }
      ]);
      return;
    }
    sendSse(res, [
      ...responseText('msg2', 0, 'Done: found ship', 'final_answer'),
      responseDone('r2', { input: 12, output: 4, cost: 0.02 }, [
        { type: 'message', id: 'msg2', role: 'assistant', status: 'completed', phase: 'final_answer', content: [{ type: 'output_text', text: 'Done: found ship', annotations: [] }] }
      ])
    ]);
  });

  const provider = createOpenAI({ apiKey: 'test-key', baseURL });
  const lookup = tool({
    name: 'lookup',
    description: 'Lookup',
    input: z.object({ q: z.string() }),
    execute: ({ q }) => `found ${q}`
  });

  const updates = [];
  const agent = new Agent({
    llm: fromAI(model => provider.responses(model), {
      providerOptions: { openai: { passThroughUnsupportedFiles: true } }
    }),
    tools: [lookup]
  });

  const result = await agent.run({
    model: 'anthropic/claude-sonnet-4',
    goal: [
      { type: 'text', text: 'Inspect all' },
      { type: 'file', data: 'data:image/png;base64,AAAA', mediaType: 'image/png', filename: 'image.png' },
      { type: 'file', data: 'data:audio/wav;base64,QUJD', mediaType: 'audio/wav', filename: 'audio.wav' },
      { type: 'file', data: 'data:application/pdf;base64,JVBERg==', mediaType: 'application/pdf', filename: 'spec.pdf' }
    ],
    onUpdate: update => updates.push(update)
  });

  assert.equal(result.status, 'completed', JSON.stringify(result));
  assert.equal(result.content, 'Done: found ship');
  assert.deepEqual(updates.filter(({ type }) => type === 'text').map(({ type, text }) => [type, text]), [
    ['text', 'Checking '],
    ['text', 'Done: found ship']
  ]);
  assert.equal(result.state.usage.totalTokens, 31);
  assert.ok(Math.abs((result.state.usage.cost ?? 0) - 0.03) < 1e-9);
  assert.equal(requests[0].model, 'anthropic/claude-sonnet-4');
  assert.equal(requests[0].stream, true);
  assert.deepEqual(
    requests[0].input[1].content.map(part => part.type),
    ['input_text', 'input_image', 'input_file', 'input_file']
  );
  assert.equal(requests[0].input[1].content[2].file_data, 'data:audio/wav;base64,QUJD');
  assert.equal(requests[1].input.at(-1).type, 'function_call_output');
  assert.equal(requests[1].input.at(-1).output, 'found ship');
  assert.equal(requests[1].input.find(item => item.role === 'assistant').phase, undefined);
});

test('fromAI preserves APICallError details for host error mapping', async t => {
  const { baseURL } = await startMockProvider(t, (_body, res) => {
    res.writeHead(401, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: { message: 'Invalid key', code: 401 } }));
  });

  const provider = createOpenAI({ apiKey: 'bad', baseURL });
  const caller = fromAI(model => provider.responses(model), { maxRetries: 0 });

  await assert.rejects(
    caller.call({ model: 'm', systemPrompt: 's', messages: [{ role: 'user', content: 'hi' }] }),
    err => APICallError.isInstance(err) && err.statusCode === 401
  );
});

test('fromAI streams thought and ordered text', async () => {
  const model = new MockLanguageModelV4({
    doStream: async () => ({
      stream: new ReadableStream({
        start(controller) {
          controller.enqueue({ type: 'stream-start', warnings: [] });
          controller.enqueue({ type: 'reasoning-start', id: 'r1' });
          controller.enqueue({ type: 'reasoning-delta', id: 'r1', delta: 'Plan' });
          controller.enqueue({ type: 'reasoning-end', id: 'r1' });
          controller.enqueue({ type: 'text-start', id: 'c1', providerMetadata: { openai: { phase: 'commentary' } } });
          controller.enqueue({ type: 'text-delta', id: 'c1', delta: 'Searching' });
          controller.enqueue({ type: 'text-end', id: 'c1' });
          controller.enqueue({ type: 'text-start', id: 't1', providerMetadata: { openai: { phase: 'final_answer' } } });
          controller.enqueue({ type: 'text-delta', id: 't1', delta: 'Done' });
          controller.enqueue({ type: 'text-end', id: 't1' });
          controller.enqueue({
            type: 'finish',
            finishReason: { unified: 'stop', raw: 'stop' },
            usage: {
              inputTokens: { total: 1, noCache: 1, cacheRead: undefined, cacheWrite: undefined },
              outputTokens: { total: 2, text: 1, reasoning: 1 }
            }
          });
          controller.close();
        }
      })
    })
  });
  const updates = [];

  const response = await fromAI(model).call({
    model: 'mock',
    systemPrompt: '',
    messages: [{ role: 'user', content: 'Continue' }],
    onUpdate: update => updates.push(update)
  });

  assert.deepEqual(response.message.content.map(part => part.type), ['reasoning', 'text']);
  assert.equal(response.message.content[0].text, 'Plan');
  assert.equal(response.message.content[1].text, 'SearchingDone');
  assert.deepEqual(updates.map(({ type, text }) => [type, text]), [
    ['thought', 'Plan'],
    ['thought_end', undefined],
    ['text', 'Searching'],
    ['text', 'Done']
  ]);
});

test('fromAI keeps ordered text and tool parts separate from thought', async () => {
  const model = new MockLanguageModelV4({
    doStream: async () => ({
      stream: new ReadableStream({
        start(controller) {
          controller.enqueue({ type: 'stream-start', warnings: [] });
          controller.enqueue({ type: 'reasoning-start', id: 'r1' });
          controller.enqueue({ type: 'reasoning-delta', id: 'r1', delta: 'A reasoning paragraph.' });
          controller.enqueue({ type: 'reasoning-end', id: 'r1' });
          controller.enqueue({ type: 'text-start', id: 'c1', providerMetadata: { openai: { phase: 'commentary' } } });
          controller.enqueue({ type: 'text-delta', id: 'c1', delta: 'Reviewing ' });
          controller.enqueue({ type: 'text-delta', id: 'c1', delta: 'tool labels' });
          controller.enqueue({ type: 'text-end', id: 'c1' });
          controller.enqueue({ type: 'text-start', id: 'p1' });
          controller.enqueue({ type: 'text-delta', id: 'p1', delta: 'I found the event ordering issue.' });
          controller.enqueue({ type: 'text-end', id: 'p1' });
          controller.enqueue({ type: 'tool-input-start', id: 't1', toolName: 'lookup' });
          controller.enqueue({ type: 'tool-input-delta', id: 't1', delta: '{"query":"Review' });
          controller.enqueue({ type: 'tool-input-delta', id: 't1', delta: 'ing ' });
          controller.enqueue({ type: 'tool-input-delta', id: 't1', delta: 'tool labels"}' });
          controller.enqueue({ type: 'tool-input-end', id: 't1' });
          controller.enqueue({ type: 'tool-call', toolCallId: 't1', toolName: 'lookup', input: { query: 'Reviewing tool labels', exact: true } });
          controller.enqueue({
            type: 'finish',
            finishReason: { unified: 'tool-calls', raw: 'tool_calls' },
            usage: {
              inputTokens: { total: 1, noCache: 1, cacheRead: undefined, cacheWrite: undefined },
              outputTokens: { total: 2, text: 1, reasoning: 1 }
            }
          });
          controller.close();
        }
      })
    })
  });
  const updates = [];
  const inputs = [];

  const response = await fromAI(model).call({
    model: 'mock',
    systemPrompt: '',
    messages: [{ role: 'user', content: 'Inspect tool labels' }],
    tools: [{ function: { name: 'lookup', description: 'Lookup', parameters: { type: 'object', properties: { query: { type: 'string' } } } } }],
    onUpdate: update => updates.push(update),
    onToolInput: (_id, _name, input) => inputs.push(input)
  });

  assert.deepEqual(response.message.content.map(part => part.type), ['reasoning', 'text', 'tool-call']);
  assert.deepEqual(response.message.content.slice(1).map(part => part.type === 'tool-call' ? [part.toolName, part.input] : part.text), [
    'Reviewing tool labelsI found the event ordering issue.',
    ['lookup', { query: 'Reviewing tool labels', exact: true }]
  ]);
  assert.deepEqual(updates.filter(({ type }) => type === 'text').map(({ text }) => text), [
    'Reviewing ',
    'tool labels',
    'I found the event ordering issue.'
  ]);
  assert.deepEqual(inputs, [
    {},
    { query: 'Review' },
    { query: 'Reviewing' },
    { query: 'Reviewing tool labels' },
    { query: 'Reviewing tool labels', exact: true }
  ]);
});
