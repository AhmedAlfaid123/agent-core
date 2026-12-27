import type {
  AgentEvent,
  ModelMessage,
  AgentState,
  ApprovalDecision,
  ContextSummary,
  InterruptRequest,
  LLM,
  RunResult,
  RunCheckpoint,
  TokenUsage,
  UserContent
} from '../types.js';
import type { Agent, AgentStream, ExecutionOptions, RunOptions } from './Agent.js';
import { mergeUsage } from '../utils/message.js';

export interface SessionTurnOptions<TData = unknown> extends ExecutionOptions<TData> {
  metadata?: Record<string, unknown>;
}

interface PendingTurn<TData> {
  state: AgentState<TData>;
  options: ExecutionOptions<TData>;
}

/** Stateful multi-turn conversation controller backed by a stateless `Agent`. */
export class AgentSession<TData = unknown> {
  private messages: ModelMessage[];
  private contextSummary?: ContextSummary;
  private usage: TokenUsage = { promptTokens: 0, completionTokens: 0, totalTokens: 0 };
  private pendingTurn: PendingTurn<TData> | null = null;
  private defaultModel?: string;
  private defaultLlm?: LLM;
  private defaultSystemPrompt?: string;
  private contextLimit?: number;
  private busy = false;

  constructor(
    private agent: Agent<TData>,
    options?: {
      initialHistory?: ModelMessage[];
      contextSummary?: ContextSummary;
      contextLimit?: number;
      model?: string;
      llm?: LLM;
      systemPrompt?: string;
    }
  ) {
    this.messages = options?.initialHistory ? [...options.initialHistory] : [];
    this.contextSummary = options?.contextSummary;
    this.defaultModel = options?.model;
    this.defaultLlm = options?.llm;
    this.defaultSystemPrompt = options?.systemPrompt;
    this.contextLimit = options?.contextLimit;
  }

  /** Sends a user message, preserves updated history and summary, and returns the run result. */
  async send(input: UserContent, options?: SessionTurnOptions<TData>): Promise<RunResult<TData>> {
    const release = this.enter();
    try {
      const turn = this.createTurn(input, options);
      const result = await this.agent.run(turn.runOptions);
      this.applyResult(result, turn.resumeOptions);
      return result;
    } finally {
      release();
    }
  }

  /** Streams events for a user turn while updating session state before iteration ends. */
  stream(input: UserContent, options?: SessionTurnOptions<TData>): AgentStream<TData> {
    const release = this.enter();
    try {
      const turn = this.createTurn(input, options);
      const stream = this.agent.stream(turn.runOptions);
      const settled = stream.result
        .then(result => {
          this.applyResult(result, turn.resumeOptions);
          return result;
        })
        .finally(release);
      settled.catch(() => {});

      const iterate = async function* (): AsyncGenerator<AgentEvent> {
        let streamFailed = false;
        try {
          for await (const event of stream) {
            yield event;
          }
        } catch (error) {
          streamFailed = true;
          throw error;
        } finally {
          if (streamFailed) { await settled.catch(() => {}); }
          else { await settled; }
        }
      };

      return { [Symbol.asyncIterator]: iterate, result: settled };
    } catch (error) {
      release();
      throw error;
    }
  }

  /** Approves the active pending interrupt and continues the turn. */
  approve(userFeedback?: string, options?: Omit<SessionTurnOptions<TData>, 'metadata'>): Promise<RunResult<TData>> {
    return this.resume({ approved: true, userFeedback }, options);
  }

  /** Rejects the active pending interrupt and continues the turn. */
  reject(userFeedback?: string, options?: Omit<SessionTurnOptions<TData>, 'metadata'>): Promise<RunResult<TData>> {
    return this.resume({ approved: false, userFeedback }, options);
  }

  /** Resumes an interrupted turn with an explicit approval decision. */
  async resume(
    decision: ApprovalDecision,
    options?: Omit<SessionTurnOptions<TData>, 'metadata'>
  ): Promise<RunResult<TData>> {
    const release = this.enter();
    try {
      const pending = this.pendingTurn;
      if (!pending) {
        throw new Error('Session has no pending interrupt to resume.');
      }

      const normalized = typeof decision === 'boolean' ? { approved: decision } : decision;
      const resumeOptions = this.resolveTurnDefaults(options, pending.options);
      const result = await this.agent.resume(pending.state, { ...normalized, ...resumeOptions });
      this.applyResult(result, { ...resumeOptions, signal: undefined });
      return result;
    } finally {
      release();
    }
  }

  /** Restores a saved turn, including any approval that was still pending. */
  async recover(checkpoint: RunCheckpoint<TData>, options?: ExecutionOptions<TData>): Promise<RunResult<TData>> {
    const release = this.enter();
    try {
      if (this.pendingTurn) { throw new Error('Session has a pending interrupt.'); }
      const resolved = this.resolveTurnDefaults(options);
      const result = await this.agent.recover(checkpoint, resolved);
      this.applyResult(result, { ...resolved, signal: undefined });
      return result;
    } finally {
      release();
    }
  }

  /** Clears conversation messages, summary, and any pending interrupt. */
  reset(): void {
    if (this.busy) { throw new Error('Cannot reset a session while a turn is in progress.'); }
    this.messages = [];
    this.contextSummary = undefined;
    this.pendingTurn = null;
    this.usage = { promptTokens: 0, completionTokens: 0, totalTokens: 0 };
  }

  getHistory(): readonly ModelMessage[] { return this.messages; }
  getSummary(): ContextSummary | undefined { return this.contextSummary; }
  getUsage(): TokenUsage { return mergeUsage(this.usage, this.pendingTurn?.state.usage); }
  getPendingInterrupt(): InterruptRequest | undefined { return this.pendingTurn?.state.pendingInterrupt ?? undefined; }

  private resolveTurnDefaults(
    options?: Omit<SessionTurnOptions<TData>, 'metadata'>,
    previous?: ExecutionOptions<TData>
  ): ExecutionOptions<TData> {
    return {
      model: this.defaultModel,
      llm: this.defaultLlm,
      systemPrompt: this.defaultSystemPrompt,
      ...pickDefined(previous),
      ...pickDefined(options),
      signal: options?.signal
    };
  }

  private createTurn(input: UserContent, options?: SessionTurnOptions<TData>): {
    runOptions: RunOptions<TData>;
    resumeOptions: ExecutionOptions<TData>;
  } {
    if (this.pendingTurn) {
      throw new Error('Session has a pending approval interrupt. Resolve it with approve()/reject()/resume() first.');
    }

    const executionOptions = this.resolveTurnDefaults(options);
    return {
      runOptions: {
        goal: input,
        history: this.messages,
        contextSummary: this.contextSummary,
        contextLimit: this.contextLimit,
        ...executionOptions,
        metadata: options?.metadata
      },
      resumeOptions: { ...executionOptions, signal: undefined }
    };
  }

  private applyResult(result: RunResult<TData>, options: ExecutionOptions<TData>): void {
    this.messages = [...result.state.messages];
    this.contextSummary = result.state.contextSummary;
    this.pendingTurn = result.status === 'interrupted' ? { state: result.state, options } : null;
    if (this.pendingTurn) { return; }

    this.usage = mergeUsage(this.usage, result.state.usage);
  }

  private enter(): () => void {
    if (this.busy) { throw new Error('A session turn is already in progress.'); }
    this.busy = true;
    return () => { this.busy = false; };
  }
}

function pickDefined<T extends object>(obj?: T): Partial<T> {
  if (!obj) { return {}; }
  return Object.fromEntries(Object.entries(obj).filter(([, value]) => value !== undefined)) as Partial<T>;
}
