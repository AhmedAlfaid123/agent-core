/**
 * @module @zerone-ai/agent-core
 * Stateless AI agent runtime with ergonomic tool builders, multi-agent composition,
 * HITL approvals, durable memory, structured output, and context budgeting.
 */

export * from './types.js';
export {
  Agent,
  DEFAULT_CONTEXT_LIMIT,
  type AgentOptions,
  type AgentStream,
  type ExecutionOptions,
  type ResumeOptions,
  type RunOptions
} from './agent/Agent.js';
export { AgentSession, type SessionTurnOptions } from './agent/Session.js';
export {
  createInterrupt,
  dispatchTool,
  toToolDefinitions,
  toToolParameters,
  tool,
  validateToolInput,
  type ToolConfig
} from './tools/tool.js';
export { compilePrompt } from './prompt/compile.js';
export { ContextChecker, type ContextCheckOptions } from './context/Checker.js';
export { ExecutionGuard, type GuardResult } from './guardrails/Guard.js';
export { InMemoryStore } from './memory/Memory.js';
export {
  adaptMcpTool,
  connectMcpServer,
  createMcpTools,
  type ConnectedMcpClient,
  type McpCallResult,
  type McpRegistration,
  type McpRemoteConfig,
  type McpServerConfig,
  type McpToolClient,
  type McpToolOptions
} from './adapters/mcp.js';
export { discoverSkillSources, type SkillSource } from './skills/loader.js';
export { parseJsonObject, parseJsonValue } from './utils/parse.js';
export { estimateMessageTokens, estimateTokens, getAssistantText, getMessageText } from './utils/message.js';
