import type { output, ZodType } from 'zod';
import type { AssistantModelMessage, ModelMessage, ToolCallPart } from 'ai';

export type { AssistantContent, AssistantModelMessage, ModelMessage, ToolCallPart, UserContent } from 'ai';

/** Token usage counts and estimated cost for an execution step or session. */
export interface TokenUsage {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  cost?: number;
}

/** Custom token counting function for model-specific context budgeting. */
export type TokenEstimator = (text: string) => number;

export type MemoryKind = 'preference' | 'fact' | 'decision';
export type MemorySource = 'user' | 'tool';

/** A durable, evidence-backed item returned by memory extraction. */
export interface MemoryEntry {
  kind: MemoryKind;
  key: string;
  value: string;
  evidence: string;
  updatedAt: number;
}

/** A named memory area supplied by the application. */
export interface MemoryScope {
  id: string;
  description: string;
  sources?: MemorySource[];
  kinds?: MemoryKind[];
}

/** Changes the memory store applies together within one scope. */
export interface MemoryUpdate {
  save: MemoryEntry[];
  forget: string[];
}

/** Persistence boundary for agent-managed memory. */
export interface MemoryStore {
  read(scope: string): Promise<MemoryEntry[]>;
  update(scope: string, change: MemoryUpdate): Promise<void>;
}

/** Durable memory configuration for an agent. */
export interface MemoryOptions {
  store: MemoryStore;
  scopes?: MemoryScope[];
}

/** Normalized request passed to an LLM adapter. */
export interface LLMRequest {
  model: string;
  systemPrompt: string;
  messages: ModelMessage[];
  tools?: unknown[];
  maxTokens?: number;
  temperature?: number;
  signal?: AbortSignal;
  onUpdate?: (update: StreamEvent) => void;
  onToolInput?: (toolCallId: string, toolName: string, input: Record<string, unknown>) => void;
}

/** Ordered assistant output returned by an LLM adapter. */
export interface LLMResponse {
  message: AssistantModelMessage;
  usage?: TokenUsage;
}

export type LLMCallable = (request: LLMRequest) => Promise<LLMResponse>;

/** Adapter boundary around any model provider or SDK. */
export interface LLMCaller {
  model?: string;
  call: LLMCallable;
}

export type LLM = LLMCaller | LLMCallable;

/** Incremental update emitted by the model while generating text or thought. */
export type StreamEvent =
  | { type: 'text'; text: string; content: string }
  | { type: 'thought'; text: string; content: string }
  | { type: 'thought_end' };

export type StreamUpdate = StreamEvent | { type: 'complete'; content: string };

/** Standard result returned by tool execution. */
export interface ToolResult {
  content: string;
  isError: boolean;
  [key: string]: unknown;
}

/** Flexible return types accepted by the ergonomic `tool()` builder. */
export type ToolOutput =
  | ToolResult
  | string
  | number
  | boolean
  | Record<string, unknown>
  | unknown[]
  | void;

/** Runtime context passed to a tool during execution. */
export interface ToolContext {
  messages: readonly ModelMessage[];
  metadata?: Record<string, unknown>;
  signal?: AbortSignal;
  model?: string;
  llm?: LLMCaller;
  onApproval?: ApprovalHandler;
}

interface ToolBase {
  name: string;
  description: string;
  requireApproval?: boolean;
  timeoutMs?: number;
  toFunctionDefinition?(): unknown;
}

/** Local tool validated with a Zod object schema. */
export interface AgentTool<TSchema extends ZodType = ZodType> extends ToolBase {
  inputSchema: TSchema;

  execute(
    input: output<TSchema>,
    context: ToolContext
  ): Promise<ToolResult>;
}

/** Tool discovered from an MCP server and executed through its client. */
export interface McpTool extends ToolBase {
  inputSchema: Record<string, unknown>;

  execute(
    input: unknown,
    context: ToolContext
  ): Promise<ToolResult>;
}

export type Tool = AgentTool | McpTool;

export interface ContextBreakdown {
  system: number;
  messages: number;
  tools: number;
  toolResults: number;
}

/** Context window consumption estimate and breakdown. */
export interface ContextUsage {
  used: number;
  limit: number;
  percentage: number;
  breakdown: ContextBreakdown;
}

export type AgentStatus =
  | 'running'
  | 'interrupted'
  | 'completed'
  | 'failed'
  | 'aborted';

/** Human-in-the-loop approval request emitted when a gated tool is called. */
export interface InterruptRequest {
  id: string;
  reason: 'tool_approval';
  toolName: string;
  toolInput: Record<string, unknown>;
  message: string;
  timestamp: number;
}

export type RunStatus =
  | { type: 'idle' }
  | { type: 'running' }
  | { type: 'approval'; interrupt: InterruptRequest }
  | { type: 'paused'; interrupt?: InterruptRequest };

/** Decision returned by `onApproval` or passed to `resume()`. */
export type ApprovalDecision =
  | boolean
  | {
      approved: boolean;
      userFeedback?: string;
    };

export type ApprovalHandler = (
  interrupt: InterruptRequest
) => Promise<ApprovalDecision> | ApprovalDecision;

/** Interception result returned from `beforeTool`. */
export type BeforeToolDecision =
  | void
  | { action?: 'allow' }
  | { action: 'modify'; input: Record<string, unknown> }
  | { action: 'block'; reason?: string };

/** Optional execution limits. Omit a field to leave that limit disabled. */
export interface ExecutionLimits {
  maxSteps?: number;
  maxTokenBudget?: number;
}

/** Automatic context summarization thresholds and sizing. */
export interface CompactionOptions {
  triggerRatio?: number;
  recentRatio?: number;
  summaryTokens?: number;
  maxSummaryShare?: number;
}

/** Summary of earlier message history before an exclusive index. */
export interface ContextSummary {
  text: string;
  through: number;
}

/** Unified event stream emitted by `agent.stream()` and `hooks.onEvent`. */
export type AgentEvent =
  | { type: 'step_start'; step: number; state: AgentState }
  | { type: 'context_usage'; usage: ContextUsage }
  | { type: 'compaction'; summary: ContextSummary }
  | StreamEvent
  | { type: 'tool_input'; toolCallId: string; toolName: string; input: Record<string, unknown>; step: number }
  | { type: 'tool_call'; toolCallId: string; toolName: string; input: Record<string, unknown>; step: number }
  | { type: 'tool_start'; toolCallId: string; toolName: string; input: Record<string, unknown>; step: number }
  | { type: 'tool_result'; toolCallId: string; toolName: string; result: ToolResult; step: number }
  | { type: 'interrupt'; interrupt: InterruptRequest }
  | { type: 'step_end'; step: number; state: AgentState }
  | { type: 'complete'; content: string; data?: unknown; state: AgentState }
  | { type: 'error'; error: string; state: AgentState }
  | { type: 'aborted'; state: AgentState };

/** Lifecycle handlers for observing and intercepting agent execution. */
export interface AgentHooks {
  onEvent?: (event: AgentEvent) => Promise<void> | void;
  onStepStart?: (stepNumber: number, state: AgentState) => Promise<void> | void;
  onStepEnd?: (stepNumber: number, state: AgentState) => Promise<void> | void;
  onContextUsage?: (usage: ContextUsage) => Promise<void> | void;
  onToolCall?: (
    toolName: string,
    toolInput: Record<string, unknown>,
    toolCallId: string,
    step: number
  ) => Promise<void> | void;
  beforeTool?: (
    toolName: string,
    toolInput: Record<string, unknown>,
    toolCallId: string,
    step: number
  ) => Promise<BeforeToolDecision> | BeforeToolDecision;
  afterTool?: (
    toolName: string,
    result: ToolResult,
    toolCallId: string,
    step: number
  ) => Promise<void> | void;
  onInterrupt?: (interrupt: InterruptRequest) => Promise<void> | void;
  onTokenBudgetExceeded?: (usage: TokenUsage, budget: number) => Promise<void> | void;
  onMemoryError?: (error: unknown) => Promise<void> | void;
}

/** Serializable snapshot of an agent session. */
export interface AgentState<TData = unknown> {
  id: string;
  status: AgentStatus;
  currentStep: number;
  contextLimit: number;
  contextSummary?: ContextSummary;
  goal: string;
  model: string;
  messages: ModelMessage[];
  usage: TokenUsage;
  pendingInterrupt?: InterruptRequest | null;
  pendingToolCalls?: ToolCallPart[];
  data?: TData;
  metadata?: Record<string, unknown>;
  createdAt: number;
  updatedAt: number;
}

/** A persisted boundary of a run. Tools may have side effects after the tools boundary. */
export interface RunCheckpoint<TData = unknown> {
  phase: 'step' | 'tools' | 'approval' | 'done';
  state: AgentState<TData>;
}

/** Result returned by `run()` or `resume()`. */
export interface RunResult<TData = unknown> {
  status: AgentStatus;
  content: string;
  data?: TData;
  state: AgentState<TData>;
  interrupt?: InterruptRequest;
}

/** Reusable skill metadata and instructions loaded on demand. */
export interface AgentSkill {
  name: string;
  description: string;
  instructions: string;
  resources?: Record<string, string>;
}

/** Bundle of tools, skills, and hooks registered together. */
export interface AgentPlugin {
  name: string;
  skills?: AgentSkill[];
  tools?: Tool[];
  hooks?: AgentHooks;
}

/** Raw tool schema conforming to MCP `listTools()`. */
export interface McpToolSchema {
  name: string;
  description?: string;
  inputSchema: Record<string, unknown>;
}
