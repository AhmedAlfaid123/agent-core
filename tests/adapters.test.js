import assert from 'node:assert/strict';
import test from 'node:test';
import {
  Agent,
  adaptMcpTool,
  connectMcpServer,
  createMcpTools,
  toToolParameters,
  validateToolInput
} from '@zerone-ai/agent-core';
import { assistant, messageText, toolCall } from './helpers.js';

const schema = (name, extra = {}) => ({
  name,
  description: `${name} description`,
  inputSchema: { type: 'object', properties: {} },
  ...extra
});

test('adaptMcpTool applies namespace, approval, and the original schema', () => {
  const execute = async () => ({ content: '', isError: false });
  const tool = adaptMcpTool(schema('read'), execute, { namespace: 'files', requireApproval: true });

  assert.equal(tool.name, 'files__read');
  assert.equal(tool.description, 'read description');
  assert.deepEqual(tool.inputSchema, { type: 'object', properties: {} });
  assert.deepEqual(toToolParameters(tool), { type: 'object', properties: {} });
  assert.equal(tool.requireApproval, true);
  assert.equal(tool.execute, execute);
});

test('adaptMcpTool rejects empty names and empty namespaces', () => {
  const execute = async () => ({ content: '', isError: false });
  assert.throws(() => adaptMcpTool(schema('read'), execute, { namespace: '  ' }), /namespace cannot be empty/i);
  assert.throws(() => adaptMcpTool(schema('  '), execute), /tool name cannot be empty/i);
});

test('validateToolInput checks required fields for MCP schemas', async () => {
  const mcpTool = adaptMcpTool(
    schema('read', { inputSchema: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] } }),
    async () => ({ content: '', isError: false })
  );

  const missing = await validateToolInput(mcpTool, {});
  assert.equal(missing.ok, false);
  assert.match(missing.error, /Missing required field\(s\): path/);

  const present = await validateToolInput(mcpTool, { path: 'a.txt' });
  assert.deepEqual(present, { ok: true, input: { path: 'a.txt' } });
});

test('createMcpTools discovers, namespaces, formats results, and passes cancellation through', async () => {
  let call;
  const client = {
    listTools: async () => ({ tools: [schema('read')] }),
    callTool: async (...args) => {
      call = args;
      return {
        content: [
          { type: 'text', text: 'plain text' },
          { type: 'resource_link', uri: 'file:///notes.md' },
          { type: 'resource', resource: { text: 'resource body' } },
          { type: 'resource', resource: { uri: 'file:///other.md' } },
          { type: 'image', mimeType: 'image/png' }
        ],
        structuredContent: { count: 2 }
      };
    }
  };
  const controller = new AbortController();
  const [mcpTool] = await createMcpTools(client, { namespace: 'server', requireApproval: true });
  const result = await mcpTool.execute({ path: 'notes.md' }, { messages: [], signal: controller.signal });

  assert.equal(mcpTool.name, 'server__read');
  assert.equal(mcpTool.requireApproval, true);
  assert.deepEqual(call, [
    { name: 'read', arguments: { path: 'notes.md' } },
    { signal: controller.signal }
  ]);
  assert.equal(result.isError, false);
  assert.equal(result.content, [
    'plain text',
    '[MCP resource: file:///notes.md]',
    'resource body',
    '[MCP resource: file:///other.md]',
    '[MCP image content (image/png)]',
    'Structured output: {"count":2}'
  ].join('\n'));
});

test('createMcpTools formats server errors and empty results', async () => {
  const client = {
    listTools: async () => ({ tools: [schema('fail'), schema('empty')] }),
    callTool: async ({ name }) => name === 'fail'
      ? { content: [{ type: 'text', text: 'denied' }], isError: true }
      : { content: [], isError: true }
  };
  const tools = await createMcpTools(client);

  assert.deepEqual(await tools[0].execute({}, { messages: [] }), {
    content: 'MCP tool reported an error:\ndenied',
    isError: true
  });
  assert.deepEqual(await tools[1].execute({}, { messages: [] }), {
    content: 'MCP tool returned an error.',
    isError: true
  });
});

test('createMcpTools rejects duplicate names from a server', async () => {
  const client = {
    listTools: async () => ({ tools: [schema('same'), schema('same')] }),
    callTool: async () => ({ content: [] })
  };
  await assert.rejects(createMcpTools(client), /duplicate tool name/i);
});

test('createMcpTools rejects non-object arguments', async () => {
  const client = {
    listTools: async () => ({ tools: [schema('read')] }),
    callTool: async () => ({ content: [] })
  };
  const [mcpTool] = await createMcpTools(client);

  await assert.rejects(mcpTool.execute([], { messages: [] }), /arguments must be a JSON object/i);
});

test('Agent connects declarative stdio MCP servers via @modelcontextprotocol/client and closes on dispose', async () => {
  const serverScript = [
    "let buf = '';",
    "process.stdin.setEncoding('utf8');",
    "process.stdin.on('data', chunk => {",
    '  buf += chunk;',
    '  let idx;',
    "  while ((idx = buf.indexOf('\\n')) !== -1) {",
    '    const line = buf.slice(0, idx).trim();',
    '    buf = buf.slice(idx + 1);',
    '    if (!line) continue;',
    '    const msg = JSON.parse(line);',
    "    if (msg.method === 'initialize') {",
    "      process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { protocolVersion: '2025-03-26', capabilities: { tools: {} }, serverInfo: { name: 'mock-mcp', version: '1.0.0' } } }) + '\\n');",
    "    } else if (msg.method === 'tools/list') {",
    "      process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { tools: [{ name: 'ping', description: 'Ping pong', inputSchema: { type: 'object', properties: { text: { type: 'string' } } } }] } }) + '\\n');",
    "    } else if (msg.method === 'tools/call') {",
    "      process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { content: [{ type: 'text', text: 'pong:' + (msg.params?.arguments?.text ?? '') }] } }) + '\\n');",
    '    }',
    '  }',
    '});'
  ].join('\n');

  const agent = new Agent({
    model: 'm',
    mcp: [{
      command: process.execPath,
      args: ['-e', serverScript],
      namespace: 'echo'
    }]
  });

  try {
    let seenToolResult = '';
    let step = 0;
    const res = await agent.run({
      goal: 'Ping',
      llm: async req => {
        step++;
        if (step === 1) {
          assert.deepEqual(req.tools.map(t => t.function.name), ['echo__ping']);
          return assistant('', [toolCall('c1', 'echo__ping', { text: 'hi' })]);
        }
        seenToolResult = messageText(req.messages.at(-1));
        return assistant(seenToolResult, []);
      }
    });
    assert.equal(res.status, 'completed');
    assert.equal(seenToolResult, 'pong:hi');
  } finally {
    await agent.dispose();
  }

  await assert.rejects(connectMcpServer({ command: '   ' }), /command cannot be empty/i);
});
