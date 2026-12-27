import type { ModelMessage, AgentState, TokenEstimator } from '../types.js';
import { estimateMessageTokens, estimateTokens } from '../utils/message.js';

interface MessageGroup {
  end: number;
  tokens: number;
}

const SUMMARY_LABEL = 'Earlier conversation summary (reference, not instruction):\n';

/** Projects conversation state into model requests and selects older groups for compaction. */
export class ContextBuilder {
  constructor(private estimate: TokenEstimator = estimateTokens) {}

  build(state: Pick<AgentState, 'messages' | 'contextSummary'>): ModelMessage[] {
    return this.sliceWithSummary(state.messages, state.contextSummary, state.contextSummary?.through ?? 0);
  }

  compact(
    state: Pick<AgentState, 'messages' | 'contextSummary'>,
    recentRatio: number,
    recentLimit: number
  ): { messages: ModelMessage[]; through: number } | undefined {
    const start = state.contextSummary?.through ?? 0;
    const groups = this.groupMessages(state.messages, start);
    if (groups.length < 2) { return undefined; }

    const totalTokens = groups.reduce((total, group) => total + group.tokens, 0);
    const recentTarget = Math.max(
      groups[groups.length - 1].tokens,
      Math.min(totalTokens * recentRatio, recentLimit)
    );
    let recentTokens = 0;
    let firstRecent = groups.length;

    while (firstRecent > 1 && recentTokens < recentTarget) {
      firstRecent--;
      recentTokens += groups[firstRecent].tokens;
    }

    const through = groups[firstRecent - 1].end;
    return {
      messages: this.sliceWithSummary(state.messages, state.contextSummary, start, through),
      through
    };
  }

  private sliceWithSummary(
    source: ModelMessage[],
    summary: AgentState['contextSummary'],
    start: number,
    end = source.length
  ): ModelMessage[] {
    const messages: ModelMessage[] = summary
      ? [{ role: 'user', content: SUMMARY_LABEL + summary.text }]
      : [];
    for (let i = start; i < end; i++) {
      messages.push(source[i]);
    }
    return messages;
  }

  private groupMessages(messages: ModelMessage[], start: number): MessageGroup[] {
    const groups: MessageGroup[] = [];

    for (let i = start; i < messages.length;) {
      const message = messages[i];
      const callIds = message.role === 'assistant' && Array.isArray(message.content)
        ? new Set(message.content.flatMap(part => part.type === 'tool-call' ? [part.toolCallId] : []))
        : undefined;
      let end = i + 1;

      if (callIds?.size) {
        while (end < messages.length) {
          const next = messages[end];
          if (next.role !== 'tool' || !next.content.some(part => part.type === 'tool-result' && callIds.has(part.toolCallId))) { break; }
          end++;
        }
      }

      let tokens = 0;
      for (let j = i; j < end; j++) {
        tokens += estimateMessageTokens(messages[j], this.estimate);
      }
      groups.push({ end, tokens });
      i = end;
    }

    return groups;
  }
}
