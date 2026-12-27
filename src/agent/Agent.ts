import { z, type ZodType } from 'zod';
import type {
  AgentEvent,
  AgentHooks,
  AgentPlugin,
  AgentSkill,
  AgentState,
  AgentTool,
  ApprovalHandler,
  StreamUpdate,
  CompactionOptions,
  ContextSummary,
  ContextUsage,
  ExecutionLimits,
  LLM,
  LLMCaller,
  MemoryOptions,
  ModelMessage,
  RunResult,
  RunCheckpoint,
  TokenEstimator,
  Tool,
  UserContent
} from '../types.js';
import { ContextBuilder } from '../context/Builder.js';
import { ContextChecker } from '../context/Checker.js';
import { ContextCompactor, resolveCompactionOptions } from '../context/Compactor.js';
import { ExecutionGuard } from '../guardrails/Guard.js';
import { InMemoryStore, Memory } from '../memory/Memory.js';
import { compilePrompt } from '../prompt/compile.js';
import { tool } from '../tools/tool.js';
import { connectMcpServer, createMcpTools, type McpRegistration } from '../adapters/mcp.js';
import { estimateTokens, getAssistantText, getMessageText, lastUserText } from '../utils/message.js';
import { parseOrThrow } from '../utils/parse.js';
import { AgentRegistry } from './Registry.js';
import { SkillRegistry } from './Skills.js';
import { executeRunLoop, type RunLoopConfig } from './runLoop.js';
import { AgentSession } from './Session.js';

export const DEFAULT_CONTEXT_LIMIT = 128_000;
const DEFAULT_SYSTEM_PROMPT = 'You are a helpful and autonomous AI assistant operating inside an execution runtime.';

const contextLimitSchema = z.number({ error: 'contextLimit must be a positive finite number.' }).positive('contextLimit must be a positive finite number.');
const summarySchema = z.object({
  text: z.string().trim().min(1),
  through: z.number().int().min(0)
});
const delegateSchema = z.object({ goal: z.string().trim().min(1) });

/** Shared execution overrides accepted by `run()`, `stream()`, and `resume()`. */
export interface ExecutionOptions<TData = unknown> {
  model?: string;
  llm?: LLM;
  systemPrompt?: string;
  maxTokens?: number;
  temperature?: number;
  signal?: AbortSignal;
  hooks?: AgentHooks;
  onUpdate?: (update: StreamUpdate) => void;
  onEvent?: (event: AgentEvent) => Promise<void> | void;
  onCheckpoint?: (checkpoint: RunCheckpoint) => Promise<void> | void;
  onApproval?: ApprovalHandler;
  outputSchema?: ZodType<TData>;
}

/** Configuration for constructing an `Agent` instance. */
export interface AgentOptions<TData = unknown>
  extends Omit<ExecutionOptions<TData>, 'signal' | 'onUpdate' | 'onEvent'> {
  name?: string;
  tools?: Tool[];
  skills?: AgentSkill[];
  skillsDir?: string | string[];
  plugins?: AgentPlugin[];
  mcp?: McpRegistration[];
  limits?: ExecutionLimits;
  contextLimit?: number;
  contextCompaction?: CompactionOptions;
  tokenEstimator?: TokenEstimator;
  memory?: boolean | MemoryOptions;
  parallelToolCalls?: boolean | number;
  toolTimeoutMs?: number;
}

/** Parameters for starting an execution run via `agent.run()` or `agent.stream()`. */
export interface RunOptions<TData = unknown> extends ExecutionOptions<TData> {
  goal?: UserContent;
  history?: ModelMessage[];
  messages?: ModelMessage[];
  contextSummary?: ContextSummary;
  contextLimit?: number;
  metadata?: Record<string, unknown>;
}

/** Parameters for resuming an interrupted run via `agent.resume()`. */
export interface ResumeOptions<TData = unknown> extends ExecutionOptions<TData> {
  approved: boolean;
  userFeedback?: string;
}

/** Async iterable event stream paired with the final `RunResult` promise. */
export interface AgentStream<TData = unknown> extends AsyncIterable<AgentEvent> {
  result: Promise<RunResult<TData>>;
}

/** Stateless, concurrency-safe agent runtime orchestrating tools, skills, MCP servers, approvals, memory, and context. */
export class Agent<TData = unknown> {
  readonly name?: string;

  private defaults: AgentOptions<TData>;
  private defaultLlm?: LLMCaller;
  private contextLimit: number;
  private registry: AgentRegistry;
  private skills: SkillRegistry;
  private guard: ExecutionGuard;
  private builder: ContextBuilder;
  private checker: ContextChecker;
  private compactor: ContextCompactor;
  private memory?: Memory;

  private skillsDirs: string[];
  private pendingSkillsDirs: string[];
  private pendingMcps: McpRegistration[];
  private mcpClosers: Array<() => Promise<void>> = [];
  private initPromise: Promise<void> | null = null;
  private skillsPromise: Promise<void> | null = null;
  private activeRuns = new Set<AbortController>();

  constructor(options?: AgentOptions<TData>) {
    this.defaults = options ?? {};
    this.name = options?.name;
    this.defaultLlm = options?.llm ? normalizeLlm(options.llm) : undefined;
    this.contextLimit = parseOrThrow(contextLimitSchema, options?.contextLimit ?? DEFAULT_CONTEXT_LIMIT, RangeError);

    const estimator = options?.tokenEstimator ?? estimateTokens;
    this.guard = new ExecutionGuard(options?.limits);
    this.builder = new ContextBuilder(estimator);
    this.checker = new ContextChecker(estimator);
    this.compactor = new ContextCompactor(this.checker, this.builder, resolveCompactionOptions(options?.contextCompaction));
    this.skills = new SkillRegistry();
    this.registry = new AgentRegistry(this.skills, options?.hooks);

    if (options?.memory) {
      const memOpts: MemoryOptions = options.memory === true ? { store: new InMemoryStore() } : options.memory;
      this.memory = new Memory(memOpts, estimator);
    }

    options?.tools?.forEach(t => this.registry.registerTool(t));
    options?.skills?.forEach(s => this.skills.register(s));
    options?.plugins?.forEach(p => this.registry.registerPlugin(p));

    this.skillsDirs = typeof options?.skillsDir === 'string'
      ? [options.skillsDir]
      : [...(options?.skillsDir || [])];
    this.pendingSkillsDirs = [...this.skillsDirs];
    this.pendingMcps = [...(options?.mcp || [])];
  }

  registerTool(t: Tool): this {
    this.registry.registerTool(t);
    return this;
  }

  async registerMcp(registration: McpRegistration): Promise<this> {
    const close = await this.connectMcp(registration);
    if (close) { this.mcpClosers.push(close); }
    return this;
  }

  registerPlugin(plugin: AgentPlugin): this {
    this.registry.registerPlugin(plugin);
    return this;
  }

  unregisterPlugin(name: string): boolean {
    return this.registry.unregisterPlugin(name);
  }

  registerSkill(skill: AgentSkill): this {
    this.skills.register(skill);
    return this;
  }

  registerSkillsDir(dir: string): Promise<void> {
    return this.skills.registerDir(dir);
  }

  async listSkills(): Promise<Array<Pick<AgentSkill, 'name' | 'description'>>> {
    await this.ensureSkills();
    return this.skills.list();
  }

  async readSkill(name: string, path?: string): Promise<string> {
    await this.ensureSkills();
    return this.skills.read(name, path);
  }

  /** Reloads directory-backed skills cleanly while keeping inline and plugin skills intact. */
  async reloadSkills(skillsDir?: string | string[] | null): Promise<void> {
    if (skillsDir !== undefined) {
      this.skillsDirs = skillsDir === null
        ? []
        : typeof skillsDir === 'string' ? [skillsDir] : [...skillsDir];
    }
    if (this.initPromise) { await this.initPromise.catch(() => {}); }
    await this.skills.syncDirs(this.skillsDirs);
    this.pendingSkillsDirs = [];
  }

  /** Aborts all active runs and closes any MCP server connections owned by this agent. */
  async dispose(): Promise<void> {
    this.abort();
    const closers = this.mcpClosers.splice(0);
    await Promise.allSettled(closers.map(close => close()));
  }

  /** Aborts all currently executing runs on this agent instance. */
  abort(): void {
    for (const c of this.activeRuns) { c.abort(); }
  }

  /** Executes an autonomous agent run until completion, interruption, limit, or abort. */
  async run<TRunData = TData>(goalOrOptions: UserContent | RunOptions<TRunData>): Promise<RunResult<TRunData>> {
    const options: RunOptions<TRunData> = isRunOptions(goalOrOptions) ? goalOrOptions : { goal: goalOrOptions };
    const llm = this.requireLlm(options.llm, 'run()');
    const model = options.model ?? this.defaults.model ?? llm.model;
    if (!model) { throw new Error('A model name must be configured on the Agent or passed to run().'); }

    const contextLimit = parseOrThrow(contextLimitSchema, options.contextLimit ?? this.contextLimit, RangeError);
    const messages = initMessages(options);
    validateSummary(options.contextSummary, messages.length);

    const initialState: AgentState<TRunData> = {
      id: globalThis.crypto.randomUUID(),
      status: 'running',
      currentStep: 0,
      contextLimit,
      contextSummary: options.contextSummary,
      goal: options.goal !== undefined ? getMessageText(options.goal) : lastUserText(messages),
      model,
      messages,
      usage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 },
      pendingInterrupt: null,
      metadata: options.metadata,
      createdAt: Date.now(),
      updatedAt: Date.now()
    };

    return this.withSignal(options.signal, async signal => {
      if (!signal.aborted) { await this.ensureReady(); }
      return executeRunLoop(this.loopConfig(initialState, llm, signal, options));
    });
  }

  /** Streams execution events as an `AsyncIterable` alongside the final `result` promise. */
  stream<TRunData = TData>(goalOrOptions: UserContent | RunOptions<TRunData>): AgentStream<TRunData> {
    const options: RunOptions<TRunData> = isRunOptions(goalOrOptions) ? { ...goalOrOptions } : { goal: goalOrOptions };
    const { controller, cleanup } = linkSignal(options.signal);
    let streamController: ReadableStreamDefaultController<AgentEvent>;
    let cancelled = false;
    const events = new ReadableStream<AgentEvent>({
      start: current => { streamController = current; },
      cancel: () => { cancelled = true; controller.abort(); }
    });
    const onEvent = options.onEvent;

    const result = this.run<TRunData>({
      ...options,
      signal: controller.signal,
      onEvent: async event => {
        await onEvent?.(event);
        if (!cancelled) { streamController.enqueue(event); }
      }
    }).finally(cleanup);
    result.then(
      () => { if (!cancelled) { streamController.close(); } },
      error => { if (!cancelled) { streamController.error(error); } }
    );
    result.catch(() => {});

    return { [Symbol.asyncIterator]: () => events[Symbol.asyncIterator](), result };
  }

  /** Resumes an interrupted session snapshot cleanly without mutating the caller's object. */
  async resume<TRunData = TData>(state: AgentState<TRunData>, options: ResumeOptions<TRunData>): Promise<RunResult<TRunData>> {
    if (state.status !== 'interrupted') {
      throw new Error(`Cannot resume agent state with status "${state.status}".`);
    }
    parseOrThrow(contextLimitSchema, state.contextLimit, RangeError);
    validateSummary(state.contextSummary, state.messages.length);

    const llm = this.requireLlm(options.llm, 'resume()');
    const clonedState = structuredClone(state);
    if (options.model) { clonedState.model = options.model; }

    return this.withSignal(options.signal, async signal => {
      if (!signal.aborted) { await this.ensureReady(); }
      return executeRunLoop({
        ...this.loopConfig(clonedState, llm, signal, options),
        resumeAction: { approved: options.approved, userFeedback: options.userFeedback }
      });
    });
  }

  /** Continues a persisted run without repeating tools whose outcomes are unknown. */
  async recover<TRunData = TData>(checkpoint: RunCheckpoint<TRunData>, options: ExecutionOptions<TRunData>): Promise<RunResult<TRunData>> {
    const { phase } = checkpoint;
    const state = structuredClone(checkpoint.state);
    const expected = phase === 'approval' ? 'interrupted' : phase === 'done' ? 'completed' : 'running';
    if (!['step', 'tools', 'approval', 'done'].includes(phase) || state.status !== expected ||
      (phase === 'approval' && !state.pendingInterrupt)) {
      throw new Error('Invalid run checkpoint.');
    }
    parseOrThrow(contextLimitSchema, state.contextLimit, RangeError);
    validateSummary(state.contextSummary, state.messages.length);
    if (options.model) { state.model = options.model; }
    if (phase === 'approval') {
      const interrupt = state.pendingInterrupt!;
      const event: AgentEvent = { type: 'interrupt', interrupt };
      await options.onEvent?.(event);
      const hooks = this.registry.hookCaller(options.hooks);
      await hooks.call('onEvent', event);
      await hooks.call('onInterrupt', interrupt);
      return { status: 'interrupted', content: 'Execution paused for approval.', state, interrupt };
    }
    if (phase === 'done') {
      const last = state.messages.at(-1);
      const content = last?.role === 'assistant' ? getAssistantText(last.content) : '';
      options.onUpdate?.({ type: 'complete', content });
      const event: AgentEvent = { type: 'complete', content, data: state.data, state };
      await options.onEvent?.(event);
      await this.registry.hookCaller(options.hooks).call('onEvent', event);
      return { status: 'completed', content, data: state.data, state };
    }
    const llm = this.requireLlm(options.llm, 'recover()');
    return this.withSignal(options.signal, async signal => {
      if (!signal.aborted) { await this.ensureReady(); }
      return executeRunLoop({ ...this.loopConfig(state, llm, signal, options), recoverTools: phase === 'tools' });
    });
  }

  /** Creates a stateful multi-turn `AgentSession` backed by this stateless agent. */
  createSession(options?: {
    initialHistory?: ModelMessage[];
    contextSummary?: ContextSummary;
    contextLimit?: number;
    model?: string;
    llm?: LLM;
    systemPrompt?: string;
  }): AgentSession<TData> {
    return new AgentSession(this, { ...options, contextLimit: options?.contextLimit ?? this.contextLimit });
  }

  /** Exposes this `Agent` as a callable `AgentTool` that inherits parent `llm`/`model` unless overridden. */
  asTool(options?: {
    name?: string;
    description?: string;
    requireApproval?: boolean;
    model?: string;
    llm?: LLM;
  }): AgentTool<typeof delegateSchema> {
    const name = options?.name ?? this.name ?? 'delegate_agent';
    return tool({
      name,
      description: options?.description ?? `Delegates a sub-task to agent "${name}".`,
      input: delegateSchema,
      requireApproval: options?.requireApproval,
      execute: async ({ goal }, ctx) => {
        const result = await this.run({
          goal,
          llm: options?.llm ?? this.defaultLlm ?? ctx.llm,
          model: options?.model ?? this.defaults.model ?? ctx.model,
          onApproval: this.defaults.onApproval ?? ctx.onApproval,
          signal: ctx.signal,
          metadata: ctx.metadata
        });
        if (result.status === 'interrupted') {
          return {
            content: `Sub-agent "${name}" paused for approval: ${result.interrupt?.message || ''}`,
            isError: true,
            usage: result.state.usage
          };
        }
        return {
          content: result.data !== undefined ? JSON.stringify(result.data) : result.content,
          isError: result.status !== 'completed',
          usage: result.state.usage
        };
      }
    });
  }

  /** Estimates token usage of prompt, tools, memory, summary, and messages. */
  async estimateContext(options?: {
    messages?: ModelMessage[];
    contextSummary?: ContextSummary;
    systemPrompt?: string;
    contextLimit?: number;
    outputSchema?: ZodType;
    hooks?: AgentHooks;
  }): Promise<ContextUsage> {
    await this.ensureReady();

    const contextLimit = parseOrThrow(contextLimitSchema, options?.contextLimit ?? this.contextLimit, RangeError);
    const messages = options?.messages || [];
    validateSummary(options?.contextSummary, messages.length);

    const memories = this.memory
      ? await this.memory.load(this.registry.hookCaller(options?.hooks).notifyMemoryError)
      : [];

    const systemPrompt = compilePrompt({
      basePrompt: options?.systemPrompt ?? this.defaults.systemPrompt ?? DEFAULT_SYSTEM_PROMPT,
      skills: this.skills.items,
      memories,
      outputSchema: options?.outputSchema ?? this.defaults.outputSchema
    });

    return this.checker.check({
      tools: this.registry.tools,
      messages: this.builder.build({ messages, contextSummary: options?.contextSummary }),
      systemPrompt,
      contextLimit
    });
  }

  private loopConfig<TRunData>(
    state: AgentState<TRunData>,
    llm: LLMCaller,
    signal: AbortSignal,
    options: ExecutionOptions<TRunData>
  ): RunLoopConfig<TRunData> {
    return {
      state,
      llm,
      basePrompt: options.systemPrompt ?? this.defaults.systemPrompt ?? DEFAULT_SYSTEM_PROMPT,
      tools: this.registry.tools,
      skills: this.skills.items,
      hook: this.registry.hookCaller(options.hooks),
      guard: this.guard,
      builder: this.builder,
      compactor: this.compactor,
      memory: this.memory,
      signal,
      parallelToolCalls: this.defaults.parallelToolCalls ?? false,
      toolTimeoutMs: this.defaults.toolTimeoutMs,
      maxTokens: options.maxTokens ?? this.defaults.maxTokens,
      temperature: options.temperature ?? this.defaults.temperature,
      outputSchema: options.outputSchema ?? (this.defaults.outputSchema as ZodType<TRunData> | undefined),
      onApproval: options.onApproval ?? this.defaults.onApproval,
      onUpdate: options.onUpdate,
      onEvent: options.onEvent,
      onCheckpoint: options.onCheckpoint ?? this.defaults.onCheckpoint
    };
  }

  private requireLlm(override: LLM | undefined, caller: string): LLMCaller {
    const llm = override ? normalizeLlm(override) : this.defaultLlm;
    if (!llm) { throw new Error(`An LLM caller must be configured on the Agent or passed to ${caller}.`); }
    return llm;
  }

  private async ensureReady(): Promise<void> {
    if (this.pendingSkillsDirs.length === 0 && this.pendingMcps.length === 0) { return; }
    if (this.initPromise) { return this.initPromise; }

    this.initPromise = Promise.all([this.ensureSkills(), this.ensureMcps()]).then(() => undefined);

    try { await this.initPromise; } finally { this.initPromise = null; }
  }

  private async ensureSkills(): Promise<void> {
    if (this.pendingSkillsDirs.length === 0) { return; }
    if (this.skillsPromise) { return this.skillsPromise; }
    this.skillsPromise = (async () => {
      while (this.pendingSkillsDirs.length > 0) {
        await this.skills.registerDir(this.pendingSkillsDirs[0]);
        this.pendingSkillsDirs.shift();
      }
    })();
    try { await this.skillsPromise; } finally { this.skillsPromise = null; }
  }

  private async ensureMcps(): Promise<void> {
    while (this.pendingMcps.length > 0) {
      const close = await this.connectMcp(this.pendingMcps[0]);
      if (close) { this.mcpClosers.push(close); }
      this.pendingMcps.shift();
    }
  }

  private async connectMcp(registration: McpRegistration): Promise<(() => Promise<void>) | undefined> {
    if ('client' in registration) {
      const { client, ...options } = registration;
      this.registry.registerTools(await createMcpTools(client, options));
      return undefined;
    }

    const { namespace, requireApproval, timeoutMs, ...config } = registration;
    const client = await connectMcpServer(config);
    try {
      this.registry.registerTools(await createMcpTools(client, { namespace, requireApproval, timeoutMs }));
      return () => client.close();
    } catch (error) {
      await client.close().catch(() => {});
      throw error;
    }
  }

  private async withSignal<T>(parent: AbortSignal | undefined, runner: (signal: AbortSignal) => Promise<T>): Promise<T> {
    const { controller, cleanup } = linkSignal(parent);
    this.activeRuns.add(controller);

    try { return await runner(controller.signal); }
    finally {
      cleanup();
      this.activeRuns.delete(controller);
    }
  }
}

function linkSignal(parent?: AbortSignal) {
  const controller = new AbortController();
  const onAbort = () => controller.abort(parent?.reason);
  if (parent?.aborted) { controller.abort(parent.reason); }
  else { parent?.addEventListener('abort', onAbort, { once: true }); }
  return {
    controller,
    cleanup: () => parent?.removeEventListener('abort', onAbort)
  };
}

function normalizeLlm(llm: LLM): LLMCaller {
  return typeof llm === 'function' ? { call: llm } : llm;
}

function isRunOptions<TData>(value: UserContent | RunOptions<TData>): value is RunOptions<TData> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function initMessages<TData>(options: RunOptions<TData>): ModelMessage[] {
  if (options.messages) {
    if (options.goal !== undefined) { return [...options.messages, { role: 'user', content: options.goal }]; }
    if (options.messages.length === 0) { throw new Error('Either `goal` or a non-empty `messages` array must be provided.'); }
    return [...options.messages];
  }
  const base = options.history ? [...options.history] : [];
  if (options.goal !== undefined) { base.push({ role: 'user', content: options.goal }); }
  else if (base.length === 0) { throw new Error('Either `goal` or a non-empty `history`/`messages` array must be provided.'); }
  return base;
}

function validateSummary(summary: ContextSummary | undefined, messageCount: number): void {
  if (!summary) { return; }
  parseOrThrow(
    summarySchema.refine(s => s.through <= messageCount, 'Context summary cursor must be within the message history.'),
    summary,
    RangeError
  );
}
