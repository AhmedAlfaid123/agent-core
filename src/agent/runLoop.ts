import pLimit from 'p-limit';
import type { ZodType } from 'zod';
import type {
  AgentEvent,
  RunCheckpoint,
  ModelMessage,
  AgentState,
  ApprovalDecision,
  ApprovalHandler,
  StreamUpdate,
  LLMCaller,
  LLMResponse,
  RunResult,
  TokenUsage,
  Tool,
  ToolCallPart
} from '../types.js';
import type { ExecutionGuard } from '../guardrails/Guard.js';
import type { ContextBuilder } from '../context/Builder.js';
import type { ContextCompactor } from '../context/Compactor.js';
import type { Memory } from '../memory/Memory.js';
import { compilePrompt, type MemoryView } from '../prompt/compile.js';
import {
  createInterrupt,
  dispatchTool,
  toToolDefinitions,
  validateToolInput
} from '../tools/tool.js';
import { getAssistantText, mergeUsage } from '../utils/message.js';
import { formatZodIssues, parseJsonValue } from '../utils/parse.js';
import type { HookCaller } from './Registry.js';
import type { RegisteredSkill } from './Skills.js';

export interface RunLoopConfig<TData = unknown> {
  state: AgentState<TData>;
  llm: LLMCaller;
  basePrompt: string;
  tools: Map<string, Tool>;
  skills: Map<string, RegisteredSkill>;
  hook: HookCaller;
  guard: ExecutionGuard;
  builder: ContextBuilder;
  compactor: ContextCompactor;
  memory?: Memory;
  signal: AbortSignal;
  parallelToolCalls: boolean | number;
  toolTimeoutMs?: number;
  maxTokens?: number;
  temperature?: number;
  outputSchema?: ZodType<TData>;
  onApproval?: ApprovalHandler;
  onUpdate?: (update: StreamUpdate) => void;
  onEvent?: (event: AgentEvent) => Promise<void> | void;
  onCheckpoint?: (checkpoint: RunCheckpoint) => Promise<void> | void;
  recoverTools?: boolean;
  resumeAction?: { approved: boolean; userFeedback?: string };
}

type Emitter = (event: AgentEvent) => Promise<void>;
type ToolPreparation = { input?: Record<string, unknown>; errorMessage?: ModelMessage; aborted?: boolean };
type PreparedToolCall = ToolPreparation & { call: ToolCallPart };

const SKIPPED_MESSAGE = '[Skipped: Generation stopped before tool execution.]';

/** Executes a single stateless agent loop or resumes an interrupted state snapshot. */
export async function executeRunLoop<TData = unknown>(
  config: RunLoopConfig<TData>
): Promise<RunResult<TData>> {
  const {
    state, llm, basePrompt, tools, skills, hook, guard, builder,
    compactor, memory, signal, outputSchema, onUpdate, onEvent, resumeAction
  } = config;

  const emit: Emitter = async event => {
    if (event.type === 'text' || event.type === 'thought' || event.type === 'thought_end') { onUpdate?.(event); }
    if (event.type === 'complete') { onUpdate?.({ type: 'complete', content: event.content }); }
    await onEvent?.(event);
    await hook.call('onEvent', event);
  };

  try {
    const memoryViews = memory ? await memory.load(hook.notifyMemoryError) : [];
    const prompt = compilePrompt({ basePrompt, skills, memories: memoryViews, outputSchema });

    if (resumeAction) {
      const outcome = await resumeStep(config, emit);
      if (outcome) { return outcome; }
    }
    if (config.recoverTools) {
      if (state.pendingToolCalls) {
        const calls = state.pendingToolCalls;
        state.pendingToolCalls = undefined;
        await checkpoint(config, 'tools');
        const outcome = await runTools(calls, config, emit);
        if (outcome) { return outcome; }
        await endStep(state, hook, emit);
      } else {
        await closeUnknownCalls(config, emit);
      }
    }

    let retries = 0;

    while (state.status === 'running') {
      await checkpoint(config, 'step');
      if (signal.aborted) { return await finishAbort(state, emit); }

      const stepCheck = guard.checkStep(state.currentStep + 1);
      if (!stepCheck.ok) {
        return await failRun(state, stepCheck.reason || 'Step limit exceeded.', emit);
      }

      const preBudget = await checkBudget(state, guard, hook, emit);
      if (preBudget) { return preBudget; }

      state.currentStep++;
      state.updatedAt = Date.now();

      const usage = await compactor.prepare({
        state,
        tools,
        systemPrompt: prompt,
        llm,
        signal,
        onUsage: u => addUsage(state, u),
        onCompacted: summary => emit({ type: 'compaction', summary })
      });

      const compactionBudget = await checkBudget(state, guard, hook, emit);
      if (compactionBudget) { return compactionBudget; }

      await emit({ type: 'context_usage', usage });
      await hook.call('onContextUsage', usage);

      await emit({ type: 'step_start', step: state.currentStep, state });
      await hook.call('onStepStart', state.currentStep, state);

      const toolDefs = toToolDefinitions(tools);
      let chunkErr: unknown;
      let chunkChain = Promise.resolve();
      let response: LLMResponse;
      try {
        response = await llm.call({
          model: state.model,
          systemPrompt: prompt,
          messages: builder.build(state),
          tools: toolDefs.length > 0 ? toolDefs : undefined,
          maxTokens: config.maxTokens,
          temperature: config.temperature,
          signal,
          onUpdate: update => {
            chunkChain = chunkChain
              .then(() => emit(update))
              .catch(err => { chunkErr ??= err; });
          },
          onToolInput: (toolCallId, toolName, input) => {
            chunkChain = chunkChain
              .then(() => emit({ type: 'tool_input', toolCallId, toolName, input, step: state.currentStep }))
              .catch(err => { chunkErr ??= err; });
          }
        });
      } finally {
        await chunkChain;
      }
      if (chunkErr !== undefined) { throw chunkErr; }

      addUsage(state, response.usage);
      const content = getAssistantText(response.message.content);
      const parts = typeof response.message.content === 'string' ? [] : response.message.content;
      const calls = parts.filter(part => part.type === 'tool-call');

      if (signal.aborted) {
        if (calls.length) {
          state.messages.push(response.message);
          state.pendingToolCalls = calls;
          for (const call of calls) {
            const input = call.input && typeof call.input === 'object' && !Array.isArray(call.input)
              ? call.input as Record<string, unknown>
              : {};
            await emit({ type: 'tool_call', toolCallId: call.toolCallId, toolName: call.toolName, input, step: state.currentStep });
          }
          await checkpoint(config, 'tools');
        }
        return await finishAbort(state, emit);
      }

      const postBudget = await checkBudget(state, guard, hook, emit);
      if (postBudget) { return postBudget; }

      if (!content.trim() && !calls.length && parts.some(part => part.type === 'reasoning' || part.type === 'text')) {
        state.messages.push(response.message);
        await endStep(state, hook, emit);
        continue;
      }

      if (!calls.length) {
        if (outputSchema) {
          const parsed = await parseOutput(outputSchema, content);
          if (!parsed.ok) {
            if (retries < 1 && guard.checkStep(state.currentStep + 1).ok) {
              retries++;
              state.messages.push(response.message, { role: 'user', content: `Your final response failed JSON schema validation: ${parsed.error}. Return ONLY valid JSON matching the schema.` });
              await endStep(state, hook, emit);
              continue;
            }
            return await failRun(state, `Structured output validation failed: ${parsed.error}`, emit);
          }
          state.data = parsed.data;
        }

        state.messages.push(response.message);
        state.status = 'completed';
        state.updatedAt = Date.now();

        await emit({ type: 'complete', content, data: state.data, state });
        await checkpoint(config, 'done');
        await endStep(state, hook, emit);

        const completed: RunResult<TData> = { status: 'completed', content, data: state.data, state };
        await updateMemory(memory, memoryViews, completed, llm, guard, hook, signal);
        return completed;
      }

      state.messages.push(response.message);

      await checkpoint(config, 'tools');

      const outcome = await runTools(calls, config, emit);
      if (outcome) { return outcome; }

      await endStep(state, hook, emit);
    }

    return { status: state.status, content: '', data: state.data, state };
  } catch (err) {
    if (signal.aborted) { return await finishAbort(state, emit); }
    const message = err instanceof Error ? err.message : String(err);
    return await failRun(state, message, emit);
  }
}

async function checkpoint<TData>(config: RunLoopConfig<TData>, phase: RunCheckpoint['phase']): Promise<void> {
  if (config.onCheckpoint) {
    await config.onCheckpoint({ phase, state: structuredClone(config.state) });
  }
}

// A crash may have happened during a side effect. Never execute an unconfirmed call again.
async function closeUnknownCalls(config: RunLoopConfig, emit: Emitter): Promise<void> {
  const { state } = config;
  const index = state.messages.map(message => message.role).lastIndexOf('assistant');
  const message = state.messages[index];
  if (!message || message.role !== 'assistant' || typeof message.content === 'string' ||
    !message.content.some(part => part.type === 'tool-call')) {
    throw new Error('Tool checkpoint has no assistant calls.');
  }
  const resolved = new Set(state.messages.slice(index + 1).flatMap(item =>
    item.role === 'tool' ? item.content.flatMap(result => 'toolCallId' in result ? [result.toolCallId] : []) : []
  ));
  for (const call of message.content) {
    if (call.type !== 'tool-call' || resolved.has(call.toolCallId)) { continue; }
    const input = call.input && typeof call.input === 'object' && !Array.isArray(call.input)
      ? call.input as Record<string, unknown> : {};
    await emit({ type: 'tool_call', toolCallId: call.toolCallId, toolName: call.toolName, input, step: state.currentStep });
    state.messages.push(await recordToolResult(call.toolCallId, call.toolName, {
      content: 'Execution was interrupted. The outcome is unknown; verify the effect before retrying.', isError: true
    }, config, emit));
  }
}

async function resumeStep<TData>(
  config: RunLoopConfig<TData>,
  emit: Emitter
): Promise<RunResult<TData> | undefined> {
  const { state, hook, signal, resumeAction } = config;
  const pending = state.pendingInterrupt;
  const remaining = state.pendingToolCalls ? [...state.pendingToolCalls] : [];

  state.status = 'running';
  state.pendingInterrupt = null;
  state.pendingToolCalls = undefined;
  state.updatedAt = Date.now();

  if (pending) {
    if (signal.aborted) {
      state.messages.push(await recordSkipped(pending.id, pending.toolName, config, emit));
      await skipCalls(state, remaining, config, emit);
      return await finishAbort(state, emit);
    }

    if (!resumeAction?.approved) {
      state.messages.push(
        await rejectCall(pending.id, pending.toolName, resumeAction?.userFeedback, config, emit)
      );
    } else {
      await checkpoint(config, 'tools');
      const { message, aborted } = await runCall(pending.id, pending.toolName, pending.toolInput, config, emit);
      state.messages.push(message);
      if (aborted) {
        await skipCalls(state, remaining, config, emit);
        return await finishAbort(state, emit);
      }
    }
  }

  if (remaining.length > 0) {
    await checkpoint(config, 'tools');
    const outcome = await runTools(remaining, config, emit);
    if (outcome) { return outcome; }
  }

  await endStep(state, hook, emit);
  return undefined;
}

async function runTools<TData>(
  calls: ToolCallPart[],
  config: RunLoopConfig<TData>,
  emit: Emitter
): Promise<RunResult<TData> | undefined> {
  const { state, tools, hook, signal, parallelToolCalls, onApproval } = config;
  const concurrency = typeof parallelToolCalls === 'number'
    ? Math.max(1, Math.floor(parallelToolCalls))
    : parallelToolCalls ? calls.length : 1;
  const limit = pLimit(concurrency);

  for (let i = 0; i < calls.length;) {
    const batchEnd = concurrency > 1 && !tools.get(calls[i].toolName)?.requireApproval
      ? findParallelEnd(calls, i, tools)
      : i + 1;
    const batch = calls.slice(i, batchEnd);
    const prepared: PreparedToolCall[] = [];

    for (let j = 0; j < batch.length; j++) {
      const prep = await prepareCall(batch[j], config, emit);
      if (prep.aborted) {
        await appendPreparedResults(prepared, config, emit);
        if (prep.errorMessage) { state.messages.push(prep.errorMessage); }
        await skipCalls(state, calls.slice(i + j + (prep.errorMessage ? 1 : 0)), config, emit);
        return await finishAbort(state, emit);
      }
      prepared.push({ call: batch[j], input: prep.input, errorMessage: prep.errorMessage });
    }

    if (batch.length > 1) {
      const messages = await Promise.all(prepared.map(item => limit(async () => {
        if (item.errorMessage) { return item.errorMessage; }
        if (signal.aborted) { return recordSkipped(item.call.toolCallId, item.call.toolName, config, emit); }
        return (await runCall(item.call.toolCallId, item.call.toolName, item.input!, config, emit)).message;
      })));
      state.messages.push(...messages);
      if (signal.aborted) {
        await skipCalls(state, calls.slice(batchEnd), config, emit);
        return await finishAbort(state, emit);
      }
      i = batchEnd;
      continue;
    }

    const call = batch[0];
    const prep = prepared[0];
    if (prep.errorMessage) {
      state.messages.push(prep.errorMessage);
      i++;
      continue;
    }

    const input = prep.input!;
    if (tools.get(call.toolName)?.requireApproval) {
      const interrupt = createInterrupt(call.toolCallId, call.toolName, input);
      if (onApproval) {
        const decision = normalizeDecision(await onApproval(interrupt));
        if (signal.aborted) {
          state.messages.push(await recordSkipped(call.toolCallId, call.toolName, config, emit));
          await skipCalls(state, calls.slice(i + 1), config, emit);
          return await finishAbort(state, emit);
        }
        if (!decision.approved) {
          state.messages.push(await rejectCall(call.toolCallId, call.toolName, decision.userFeedback, config, emit));
          i++;
          continue;
        }
      } else {
        const remaining = calls.slice(i + 1);
        state.status = 'interrupted';
        state.pendingInterrupt = interrupt;
        state.pendingToolCalls = remaining.length > 0 ? remaining : undefined;
        state.updatedAt = Date.now();

        await checkpoint(config, 'approval');
        await emit({ type: 'interrupt', interrupt });
        await hook.call('onInterrupt', interrupt);

        return {
          status: 'interrupted',
          content: `Execution paused for Human-In-The-Loop approval on '${call.toolName}'.`,
          state,
          interrupt
        };
      }
    }

    const { message, aborted } = await runCall(call.toolCallId, call.toolName, input, config, emit);
    state.messages.push(message);
    if (aborted) {
      await skipCalls(state, calls.slice(i + 1), config, emit);
      return await finishAbort(state, emit);
    }
    i++;
  }

  return undefined;
}

function findParallelEnd(calls: ToolCallPart[], start: number, tools: Map<string, Tool>): number {
  let end = start;
  while (end < calls.length && !tools.get(calls[end].toolName)?.requireApproval) { end++; }
  return end;
}

async function prepareCall<TData>(
  call: ToolCallPart,
  config: RunLoopConfig<TData>,
  emit: Emitter
): Promise<ToolPreparation> {
  const { state, tools, hook, signal } = config;
  if (signal.aborted) { return { aborted: true }; }

  if (!call.input || typeof call.input !== 'object' || Array.isArray(call.input)) {
    const content = `Tool "${call.toolName}" input must be a JSON object.`;
    return failToolCall(call, {}, content, config, emit);
  }
  const input = call.input as Record<string, unknown>;

  const intercepted = await hook.beforeTool(call.toolName, input, call.toolCallId, state.currentStep);
  if (signal.aborted) { return { aborted: true }; }

  if (intercepted.blocked) {
    return failToolCall(call, intercepted.input, intercepted.reason, config, emit);
  }

  const validated = await validateToolInput(tools.get(call.toolName), intercepted.input);
  if (signal.aborted) { return { aborted: true }; }

  if (!validated.ok) {
    return failToolCall(
      call,
      intercepted.input,
      `Invalid input for tool "${call.toolName}": ${validated.error}`,
      config,
      emit
    );
  }

  await recordToolCall(call, validated.input, config, emit);
  if (signal.aborted) {
    return {
      aborted: true,
      errorMessage: await recordSkipped(call.toolCallId, call.toolName, config, emit)
    };
  }
  return { input: validated.input };
}

async function failToolCall<TData>(
  call: ToolCallPart,
  input: Record<string, unknown>,
  content: string,
  config: RunLoopConfig<TData>,
  emit: Emitter
): Promise<ToolPreparation> {
  await recordToolCall(call, input, config, emit);
  return {
    errorMessage: await recordToolResult(call.toolCallId, call.toolName, { content, isError: true }, config, emit)
  };
}

async function runCall<TData>(
  callId: string,
  toolName: string,
  input: Record<string, unknown>,
  config: RunLoopConfig<TData>,
  emit: Emitter
): Promise<{ message: ModelMessage; aborted: boolean }> {
  const { state, tools, signal, toolTimeoutMs } = config;

  await emit({ type: 'tool_start', toolCallId: callId, toolName, input, step: state.currentStep });

  const result = await dispatchTool(
    tools.get(toolName),
    toolName,
    input,
    { messages: state.messages, metadata: state.metadata, signal, model: state.model, llm: config.llm, onApproval: config.onApproval },
    { signal, defaultTimeoutMs: toolTimeoutMs }
  );
  if (isTokenUsage(result.usage)) { addUsage(state, result.usage); }

  return {
    message: await recordToolResult(callId, toolName, result, config, emit),
    aborted: signal.aborted
  };
}

async function recordToolCall(
  call: ToolCallPart,
  input: Record<string, unknown>,
  config: RunLoopConfig,
  emit: Emitter
): Promise<void> {
  await emit({ type: 'tool_call', toolCallId: call.toolCallId, toolName: call.toolName, input, step: config.state.currentStep });
  await config.hook.call('onToolCall', call.toolName, input, call.toolCallId, config.state.currentStep);
}

async function recordToolResult(
  callId: string,
  toolName: string,
  result: { content: string; isError: boolean },
  config: Pick<RunLoopConfig, 'state' | 'hook'>,
  emit: Emitter
): Promise<ModelMessage> {
  await config.hook.call('afterTool', toolName, result, callId, config.state.currentStep);
  await emit({ type: 'tool_result', toolCallId: callId, toolName, result, step: config.state.currentStep });
  return toolMessage(callId, toolName, result.content, result.isError);
}

async function appendPreparedResults(
  prepared: PreparedToolCall[],
  config: RunLoopConfig,
  emit: Emitter
): Promise<void> {
  for (const item of prepared) {
    const message = item.errorMessage ?? await recordSkipped(item.call.toolCallId, item.call.toolName, config, emit);
    config.state.messages.push(message);
  }
}

async function recordSkipped(
  callId: string,
  toolName: string,
  config: Pick<RunLoopConfig, 'state' | 'hook'>,
  emit: Emitter
): Promise<ModelMessage> {
  return recordToolResult(callId, toolName, { content: SKIPPED_MESSAGE, isError: true }, config, emit);
}

async function rejectCall(
  callId: string,
  toolName: string,
  userFeedback: string | undefined,
  config: RunLoopConfig,
  emit: Emitter
): Promise<ModelMessage> {
  const content = `[Human Guidance]: ${userFeedback || 'Action was rejected by user.'}`;
  return recordToolResult(callId, toolName, { content, isError: true }, config, emit);
}

async function parseOutput<TData>(
  schema: ZodType<TData>,
  content: string
): Promise<{ ok: true; data: TData } | { ok: false; error: string }> {
  let raw: unknown;
  try {
    raw = parseJsonValue(content);
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }

  const parsed = await schema.safeParseAsync(raw);
  if (!parsed.success) {
    return { ok: false, error: formatZodIssues(parsed.error.issues, 'output') };
  }
  return { ok: true, data: parsed.data };
}

async function updateMemory<TData>(
  memory: Memory | undefined,
  views: MemoryView[],
  result: RunResult<TData>,
  llm: LLMCaller,
  guard: ExecutionGuard,
  hook: HookCaller,
  signal: AbortSignal
): Promise<void> {
  if (!memory || result.status !== 'completed') { return; }
  const budget = guard.maxTokenBudget;
  const remainingTokens = budget === undefined ? undefined : budget - result.state.usage.totalTokens;
  const usage = await memory.update(views, result.state, llm, hook.notifyMemoryError, { remainingTokens, signal });
  addUsage(result.state, usage);
}

async function checkBudget<TData>(
  state: AgentState<TData>,
  guard: ExecutionGuard,
  hook: HookCaller,
  emit: Emitter
): Promise<RunResult<TData> | undefined> {
  const check = guard.checkBudget(state.usage);
  if (check.ok) { return undefined; }

  await hook.call('onTokenBudgetExceeded', state.usage, guard.maxTokenBudget ?? 0);
  return await failRun(state, check.reason || 'Budget exceeded.', emit);
}

async function endStep<TData>(state: AgentState<TData>, hook: HookCaller, emit: Emitter): Promise<void> {
  await emit({ type: 'step_end', step: state.currentStep, state });
  await hook.call('onStepEnd', state.currentStep, state);
}

async function finishAbort<TData>(state: AgentState<TData>, emit: Emitter): Promise<RunResult<TData>> {
  state.status = 'aborted';
  state.updatedAt = Date.now();
  await emit({ type: 'aborted', state });
  return { status: 'aborted', content: 'Execution aborted by signal.', state };
}

async function failRun<TData>(state: AgentState<TData>, message: string, emit: Emitter): Promise<RunResult<TData>> {
  state.status = 'failed';
  state.updatedAt = Date.now();
  await emit({ type: 'error', error: message, state });
  return { status: 'failed', content: message, state };
}

async function skipCalls<TData>(
  state: AgentState<TData>,
  calls: ToolCallPart[],
  config: RunLoopConfig<TData>,
  emit: Emitter
): Promise<void> {
  for (const call of calls) {
    state.messages.push(await recordSkipped(call.toolCallId, call.toolName, config, emit));
  }
}

function toolMessage(toolCallId: string, toolName: string, value: string, isError: boolean): ModelMessage {
  return {
    role: 'tool',
    content: [{ type: 'tool-result', toolCallId, toolName, output: { type: isError ? 'error-text' : 'text', value } }]
  };
}

function addUsage(state: AgentState, usage?: TokenUsage): void {
  state.usage = mergeUsage(state.usage, usage);
}

function normalizeDecision(decision: ApprovalDecision): { approved: boolean; userFeedback?: string } {
  return typeof decision === 'boolean' ? { approved: decision } : decision;
}

function isTokenUsage(value: unknown): value is TokenUsage {
  if (!value || typeof value !== 'object') { return false; }
  const usage = value as Partial<TokenUsage>;
  return typeof usage.promptTokens === 'number'
    && typeof usage.completionTokens === 'number'
    && typeof usage.totalTokens === 'number';
}
