import { getEncoding } from 'js-tiktoken';
import type { AssistantContent, ModelMessage, TokenEstimator, TokenUsage, UserContent } from '../types.js';

const tokenizer = getEncoding('cl100k_base');

const MEDIA_TOKENS = { image: 85, file: 100 } as const;

export const TOKEN_FRAMING_OVERHEAD = 4;

/** Estimates token count using the default `cl100k_base` tokenizer. */
export const estimateTokens: TokenEstimator = text => text ? tokenizer.encode(text).length : 0;

export function getMessageText(content: UserContent): string {
  if (typeof content === 'string') { return content; }
  return content.map(part => part.type === 'text'
    ? part.text
    : part.type === 'image' || part.mediaType?.startsWith('image/') ? '[Image]'
      : part.mediaType?.startsWith('audio/') ? '[Audio]'
        : `[File: ${part.filename ?? 'file'}]`
  ).join('\n');
}

export function getAssistantText(content: AssistantContent): string {
  if (typeof content === 'string') { return content; }
  return content.flatMap(part => part.type === 'text' ? [part.text] : []).join('');
}

export function getModelText(message: ModelMessage): string {
  if (message.role === 'user') { return getMessageText(message.content); }
  if (message.role === 'system') { return message.content; }
  if (message.role === 'assistant') { return getAssistantText(message.content); }
  return message.content.flatMap(part => part.type === 'tool-result' ? [outputText(part.output)] : []).join('\n');
}

export function lastUserText(messages: readonly ModelMessage[]): string {
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i];
    if (message.role === 'user') { return getMessageText(message.content); }
  }
  return '';
}

/** Accumulates token usage and optional provider cost immutably. */
export function mergeUsage(total: TokenUsage, usage?: TokenUsage): TokenUsage {
  if (!usage) { return total; }
  const cost = total.cost !== undefined || usage.cost !== undefined
    ? (total.cost ?? 0) + (usage.cost ?? 0)
    : undefined;
  return {
    promptTokens: total.promptTokens + usage.promptTokens,
    completionTokens: total.completionTokens + usage.completionTokens,
    totalTokens: total.totalTokens + usage.totalTokens,
    ...(cost !== undefined ? { cost } : {})
  };
}

/** Estimates one SDK message, counting media by type instead of encoding its payload. */
export function estimateMessageTokens(message: ModelMessage, estimate: TokenEstimator): number {
  const content = message.content;
  if (message.role === 'assistant' && !content.length) { return 0; }
  let tokens = TOKEN_FRAMING_OVERHEAD;
  if (typeof content === 'string') { return tokens + estimate(content); }
  for (const part of content) {
    if ('text' in part && typeof part.text === 'string') { tokens += estimate(part.text); }
    else if (part.type === 'image' || part.type === 'file') { tokens += part.type === 'image' || part.mediaType?.startsWith('image/') ? MEDIA_TOKENS.image : MEDIA_TOKENS.file; }
    else if ('input' in part) { tokens += estimate(JSON.stringify(part.input)) + TOKEN_FRAMING_OVERHEAD; }
    else if ('output' in part) { tokens += estimate(outputText(part.output)); }
    else if ('reason' in part && typeof part.reason === 'string') { tokens += estimate(part.reason); }
  }
  return tokens;
}

function outputText(output: unknown): string {
  if (!output || typeof output !== 'object') { return ''; }
  if ('value' in output) {
    const value = output.value;
    return typeof value === 'string' ? value : JSON.stringify(value) ?? '';
  }
  if ('reason' in output && typeof output.reason === 'string') { return output.reason; }
  return '';
}
