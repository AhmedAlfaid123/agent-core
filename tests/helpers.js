import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { z } from 'zod';

export function makeTool(name, execute, options = {}) {
  return {
    name,
    description: `${name} description`,
    inputSchema: z.object({}).passthrough(),
    ...options,
    execute
  };
}

export function makeLlm(...responses) {
  const calls = [];
  return {
    calls,
    llm: {
      call: async request => {
        calls.push(request);
        const response = responses.shift();
        return typeof response === 'function' ? response(request) : response;
      }
    }
  };
}

export const toolCall = (toolCallId, toolName, input = {}) => ({ type: 'tool-call', toolCallId, toolName, input });

export function assistant(text = '', calls = [], usage) {
  return {
    message: { role: 'assistant', content: [...(text ? [{ type: 'text', text }] : []), ...calls] },
    ...(usage ? { usage } : {})
  };
}

export function messageText(message) {
  return typeof message.content === 'string' ? message.content : message.content.map(part =>
    part.type === 'text' || part.type === 'reasoning' ? part.text
      : part.type === 'tool-result' && 'value' in part.output ? String(part.output.value)
        : ''
  ).join('');
}

export function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

export async function tempDir(t) {
  const dir = await mkdtemp(join(tmpdir(), 'agent-core-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  return dir;
}
