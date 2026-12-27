import type {
  ModelMessage,
  ContextBreakdown,
  ContextUsage,
  TokenEstimator,
  Tool
} from '../types.js';
import { toToolDefinitions } from '../tools/tool.js';
import { estimateMessageTokens, estimateTokens } from '../utils/message.js';

export interface ContextCheckOptions {
  tools?: Map<string, Tool> | Tool[];
  messages?: ModelMessage[];
  systemPrompt?: string;
  contextLimit: number;
}

/** Tracks and estimates token consumption across system prompt, messages, and tool definitions. */
export class ContextChecker {
  private cachedSystemPrompt = '';
  private cachedSystemTokens = 0;
  private cachedTools = '';
  private cachedToolsTokens = 0;

  constructor(private estimate: TokenEstimator = estimateTokens) {}

  check(options: ContextCheckOptions): ContextUsage {
    const { tools, messages, systemPrompt = '', contextLimit } = options;

    if (systemPrompt !== this.cachedSystemPrompt) {
      this.cachedSystemPrompt = systemPrompt;
      this.cachedSystemTokens = this.estimate(systemPrompt);
    }
    const systemTokens = this.cachedSystemTokens;

    let toolsTokens = 0;
    if (tools) {
      const serialized = this.serializeTools(tools);
      if (serialized !== this.cachedTools) {
        this.cachedTools = serialized;
        this.cachedToolsTokens = serialized ? this.estimate(serialized) : 0;
      }
      toolsTokens = this.cachedToolsTokens;
    }

    let messagesTokens = 0;
    let toolResultsTokens = 0;

    if (messages) {
      for (const msg of messages) {
        const tokens = estimateMessageTokens(msg, this.estimate);
        if (msg.role === 'tool') {
          toolResultsTokens += tokens;
        } else {
          messagesTokens += tokens;
        }
      }
    }

    const used = systemTokens + toolsTokens + messagesTokens + toolResultsTokens;
    const ratio = contextLimit > 0 ? used / contextLimit : 0;

    const breakdown: ContextBreakdown = {
      system: systemTokens,
      messages: messagesTokens,
      tools: toolsTokens,
      toolResults: toolResultsTokens
    };

    return {
      percentage: Math.min(100, Math.round(ratio * 100)),
      used,
      limit: contextLimit,
      breakdown
    };
  }

  private serializeTools(tools: Map<string, Tool> | Tool[]): string {
    const defs = toToolDefinitions(tools) as Array<Record<string, unknown>>;
    if (!defs.length) { return ''; }

    const sorted = [...defs].sort((a, b) => toolDefName(a).localeCompare(toolDefName(b)));
    return JSON.stringify(sorted);
  }
}

function toolDefName(def: Record<string, unknown>): string {
  if (typeof def.name === 'string') { return def.name; }
  const fn = def.function;
  if (fn && typeof fn === 'object' && 'name' in fn && typeof fn.name === 'string') {
    return fn.name;
  }
  return '';
}
