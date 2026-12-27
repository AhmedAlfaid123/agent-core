import { z } from 'zod';
import type { ExecutionLimits, TokenUsage } from '../types.js';
import { parseOrThrow } from '../utils/parse.js';

export interface GuardResult {
  ok: boolean;
  reason?: string;
}

const limitsSchema = z.object({
  maxSteps: z.number().int().min(1).optional(),
  maxTokenBudget: z.number().positive().optional()
});

/** Enforces optional step-count and token-budget limits. */
export class ExecutionGuard {
  private limits: ExecutionLimits;

  constructor(limits?: ExecutionLimits) {
    this.limits = parseOrThrow(limitsSchema, limits ?? {}, RangeError);
  }

  get maxTokenBudget(): number | undefined {
    return this.limits.maxTokenBudget;
  }

  checkStep(nextStep: number): GuardResult {
    if (this.limits.maxSteps !== undefined && nextStep > this.limits.maxSteps) {
      return {
        ok: false,
        reason: `Maximum execution step limit (${this.limits.maxSteps}) reached. Preventing runaway agent execution.`
      };
    }
    return { ok: true };
  }

  checkBudget(usage: TokenUsage): GuardResult {
    if (this.limits.maxTokenBudget !== undefined && usage.totalTokens > this.limits.maxTokenBudget) {
      return {
        ok: false,
        reason: `Token budget ceiling (${this.limits.maxTokenBudget} tokens) exceeded. Current usage: ${usage.totalTokens} tokens.`
      };
    }
    return { ok: true };
  }
}
