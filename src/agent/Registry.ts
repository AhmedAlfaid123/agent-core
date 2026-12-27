import { createHooks, type Hookable } from 'hookable';
import { z } from 'zod';
import type { AgentHooks, AgentPlugin, Tool } from '../types.js';
import { toToolParameters } from '../tools/tool.js';
import { parseOrThrow } from '../utils/parse.js';
import type { SkillRegistry } from './Skills.js';

const nameSchema = z.string().trim().min(1, 'name cannot be empty.');

export interface HookCaller {
  call<K extends keyof AgentHooks>(name: K, ...args: Parameters<NonNullable<AgentHooks[K]>>): Promise<void>;
  beforeTool(
    toolName: string,
    initialInput: Record<string, unknown>,
    callId: string,
    step: number
  ): Promise<
    | { blocked: false; input: Record<string, unknown> }
    | { blocked: true; input: Record<string, unknown>; reason: string }
  >;
  notifyMemoryError(err: unknown): Promise<void>;
}

/** Manages tools, plugins, and `hookable` lifecycle hooks for an `Agent`. */
export class AgentRegistry {
  readonly tools = new Map<string, Tool>();
  readonly plugins = new Map<string, AgentPlugin>();

  private hooks: Hookable<Record<string, (...args: any[]) => Promise<any> | any>> = createHooks();
  private pluginCleanups = new Map<string, () => void>();

  constructor(private skills: SkillRegistry, baseHooks?: AgentHooks) {
    if (baseHooks) { this.hooks.addHooks(baseHooks); }
  }

  /** Builds a concurrency-safe hook dispatcher combining persistent hooks with optional per-run hooks. */
  hookCaller(runHooks?: AgentHooks): HookCaller {
    return {
      call: async (name, ...args) => {
        await this.hooks.callHook(name, ...args);
        const fn = runHooks?.[name] as ((...params: typeof args) => unknown) | undefined;
        if (fn) { await fn(...args); }
      },
      beforeTool: async (toolName, initialInput, callId, step) => {
        let input = initialInput;
        const evaluate = async (fn: NonNullable<AgentHooks['beforeTool']>): Promise<string | undefined> => {
          const decision = await fn(toolName, input, callId, step);
          if (decision?.action === 'modify') { input = decision.input; }
          else if (decision?.action === 'block') { return decision.reason || `Tool "${toolName}" was blocked by hook.`; }
          return undefined;
        };

        let reason = await this.hooks.callHookWith(async callbacks => {
          for (const cb of callbacks as Array<NonNullable<AgentHooks['beforeTool']>>) {
            const blocked = await evaluate(cb);
            if (blocked !== undefined) { return blocked; }
          }
          return undefined;
        }, 'beforeTool', [toolName, input, callId, step]);

        if (reason === undefined && runHooks?.beforeTool) {
          reason = await evaluate(runHooks.beforeTool);
        }
        return reason !== undefined ? { blocked: true, input, reason } : { blocked: false, input };
      },
      notifyMemoryError: async err => {
        try { await this.hooks.callHook('onMemoryError', err); } catch { /* Memory errors never break runs. */ }
        try { await runHooks?.onMemoryError?.(err); } catch { /* Memory errors never break runs. */ }
      }
    };
  }

  registerTool(t: Tool): void {
    if (this.tools.get(t.name) === t) { return; }
    this.registerTools([t]);
  }

  registerTools(tools: Tool[]): void {
    this.validateTools(tools);
    for (const t of tools) { this.tools.set(t.name, t); }
  }

  registerPlugin(plugin: AgentPlugin): void {
    parseOrThrow(nameSchema, plugin.name);
    const existing = this.plugins.get(plugin.name);
    if (existing) {
      if (existing === plugin) { return; }
      throw new Error(`Plugin "${plugin.name}" is already registered.`);
    }

    this.validateTools(plugin.tools || []);
    this.skills.registerMany(plugin.skills || []);
    for (const t of plugin.tools || []) { this.tools.set(t.name, t); }
    if (plugin.hooks) { this.pluginCleanups.set(plugin.name, this.hooks.addHooks(plugin.hooks)); }
    this.plugins.set(plugin.name, plugin);
  }

  unregisterPlugin(name: string): boolean {
    const plugin = this.plugins.get(name);
    if (!plugin) { return false; }

    this.pluginCleanups.get(name)?.();
    this.pluginCleanups.delete(name);
    this.skills.remove(plugin.skills || []);
    for (const t of plugin.tools || []) { this.tools.delete(t.name); }
    this.plugins.delete(name);
    return true;
  }

  private validateTools(tools: Tool[]): void {
    const pending = new Map<string, Tool>();
    for (const t of tools) {
      parseOrThrow(nameSchema, t.name);
      if (!t.toFunctionDefinition && t.inputSchema instanceof z.ZodType) {
        toToolParameters(t);
      }
      const existing = this.tools.get(t.name) || pending.get(t.name);
      if (existing) {
        throw new Error(`Tool "${t.name}" is already registered.`);
      }
      pending.set(t.name, t);
    }
  }
}
