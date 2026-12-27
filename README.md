# @zerone-ai/agent-core

[![npm version](https://img.shields.io/npm/v/@zerone-ai/agent-core)](https://www.npmjs.com/package/@zerone-ai/agent-core)
[![license](https://img.shields.io/npm/l/@zerone-ai/agent-core)](https://github.com/AhmedAlfaid123/agent-core/blob/main/LICENSE)

TypeScript runtime for tool-using agents. Connect a Vercel AI SDK model or provide an `LLM`; runs can stream, pause for approval, and recover from checkpoints.

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Runs and sessions](#runs-and-sessions)
- [Streaming](#streaming)
- [Tool approval](#tool-approval)
- [Checkpoint recovery](#checkpoint-recovery)
- [Additional features](#additional-features)
- [Links](#links)

## Install

`ai` and `zod` are peer dependencies. The example uses `@ai-sdk/openai`; install another AI SDK provider if you prefer.

The package is ESM-only.

```sh
npm install @zerone-ai/agent-core ai zod @ai-sdk/openai
```

## Quick start

Set `OPENAI_API_KEY` in your environment and replace `your-model-id` with a model supported by your provider.

```ts
import { createOpenAI } from '@ai-sdk/openai';
import { Agent, tool } from '@zerone-ai/agent-core';
import { fromAI } from '@zerone-ai/agent-core/ai-sdk';
import { z } from 'zod';

const openai = createOpenAI({ apiKey: process.env.OPENAI_API_KEY });
const agent = new Agent({
  model: 'your-model-id', // Replace with a model supported by your provider.
  llm: fromAI(model => openai.responses(model)),
  tools: [
    tool({
      name: 'lookup_order',
      description: 'Look up an order by ID.',
      input: z.object({ id: z.string() }),
      execute: ({ id }) => `Order ${id} is in transit.`
    })
  ]
});

try {
  const result = await agent.run('Where is order 42?');
  console.log(result.content);
} finally {
  await agent.dispose();
}
```

`tool()` validates model input with its Zod schema. A tool can return a string, JSON value, `void`, or `{ content, isError }` result.

`fromAI()` adapts an AI SDK `LanguageModel`. `Agent` also accepts a custom `LLM` implementation.
The examples below reuse `agent`, `tool`, and `z` from this setup.

## Runs and sessions

Use `agent.run()` for a single run. Each call starts a new state and can receive history with `history` or `messages`.

`RunResult.status` uses `AgentStatus`: `running`, `interrupted`, `completed`, `failed`, or `aborted`. `RunStatus` is the host-facing session state (`idle`, `running`, `approval`, or `paused`); `Agent` methods do not return it.

Use `agent.createSession()` when turns should share conversation history:

```ts
const session = agent.createSession();
await session.send('My name is Ada.');
const result = await session.send('What is my name?');
console.log(result.content);
```

A session keeps its history in memory for the lifetime of that `AgentSession`. Use checkpoints when a run must be recovered after the host process exits.
Use `session.stream(input)` to stream a turn while keeping the session history updated.

## Streaming

`agent.stream()` yields ordered events and exposes the final result through `stream.result`:

```ts
const stream = agent.stream('Check order 42.');

for await (const event of stream) {
  if (event.type === 'text') process.stdout.write(event.text);
}

const result = await stream.result;
```

Events include text and thought updates, tool activity, context use, compaction, interruptions, errors, aborts, and completion. Assistant text, thoughts, and tool calls keep the model's order. Breaking out of the `for await` loop aborts the run.

## Tool approval

Mark the tool for approval. Without an `onApproval` handler, the run returns an `interrupted` result for the host to resolve:

```ts
agent.registerTool(tool({
  name: 'review_action',
  description: 'Run an action after the user approves it.',
  input: z.object({ action: z.string() }),
  requireApproval: true,
  execute: ({ action }) => `Completed: ${action}`
}));

const result = await agent.run('Use review_action to remove the temporary files.');

if (result.status === 'interrupted') {
  const next = await agent.resume(result.state, { approved: true });
  console.log(next.content);
}
```

Use `{ approved: false }` to reject the call, or pass `userFeedback` to provide a reason. An `onApproval` handler can decide inline by returning a boolean or `{ approved, userFeedback }`. Sessions also expose `approve()` and `reject()` for pending requests.

## Checkpoint recovery

The package does not save checkpoints. `onCheckpoint` hands each snapshot to your storage layer; after restart, load one and pass it to `agent.recover()`. Checkpoints have one of four phases: `step`, `tools`, `approval`, or `done`.

```ts
import { readFile, writeFile } from 'node:fs/promises';
import type { RunCheckpoint } from '@zerone-ai/agent-core';

const path = 'run-checkpoint.json';
await agent.run({
  goal: 'Inspect the deployment.',
  onCheckpoint: checkpoint => writeFile(path, JSON.stringify(checkpoint), 'utf8')
});

const checkpoint = JSON.parse(await readFile(path, 'utf8')) as RunCheckpoint;
const result = await agent.recover(checkpoint, {});

if (result.status === 'interrupted') {
  await agent.resume(result.state, { approved: true });
}
```

`recover()` returns completed or approval-paused runs without rerunning them and continues an in-progress run. If a crash left a tool's outcome uncertain, it gives the model an unknown result and asks it to verify before retrying. The host may need to reconcile the tool's side effects.

## Additional features

- **Structured output:** pass a Zod `outputSchema` to `Agent` or a run to receive validated `result.data`.
- **Skills:** register `AgentSkill` values or set `skillsDir` to directories containing `SKILL.md` files.
- **Plugins:** group tools, skills, and hooks with `AgentPlugin`.
- **MCP:** pass stdio or HTTP MCP servers through `mcp`, or register a connected client. Call `agent.dispose()` to close connections.
- **Memory:** set `memory: true` for in-memory storage, or provide a `MemoryStore` for application-managed persistence.
- **Context controls:** use `limits`, `contextLimit`, and `contextCompaction` to bound or summarize runs.
- **Multi-agent:** expose an agent as a tool with `agent.asTool()`.

## Links

- **Repository:** https://github.com/AhmedAlfaid123/agent-core
- **Issues:** https://github.com/AhmedAlfaid123/agent-core/issues
- **Changelog:** [CHANGELOG.md](https://github.com/AhmedAlfaid123/agent-core/blob/main/CHANGELOG.md)
- **License:** [MIT](https://github.com/AhmedAlfaid123/agent-core/blob/main/LICENSE) — Copyright (c) 2026 Zerone AI
