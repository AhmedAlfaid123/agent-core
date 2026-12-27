import {
  jsonSchema, streamText, tool,
  type AssistantContent, type JSONSchema7, type LanguageModel, type ToolSet
} from 'ai';
import type { LLMCaller, LLMRequest, LLMResponse } from './types.js';
import { parseJsonObject } from './utils/parse.js';

type StreamParams = Parameters<typeof streamText>[0];

export type ModelTarget = LanguageModel | ((modelId: string) => LanguageModel);

export interface AIAdapterOptions {
  model?: string;
  temperature?: number;
  maxRetries?: number;
  timeout?: StreamParams['timeout'];
  providerOptions?: StreamParams['providerOptions'];
}

/** Creates an `LLMCaller` backed by Vercel AI SDK `streamText()` for any `LanguageModel` or provider factory. */
export function fromAI(target: ModelTarget, options?: AIAdapterOptions): LLMCaller {
  const bound = typeof target === 'object' && target !== null && 'modelId' in target ? target.modelId : undefined;
  const defaultModel = options?.model ?? (typeof target === 'string' ? target : bound);

  return {
    ...(defaultModel ? { model: defaultModel } : {}),
    async call(req: LLMRequest): Promise<LLMResponse> {
      const model = typeof target === 'function' ? target(req.model) : target;
      const tools = toToolSet(req.tools);
      const temperature = req.temperature ?? options?.temperature;
      const result = streamText({
        model,
        system: req.systemPrompt || undefined,
        messages: req.messages,
        ...(tools ? { tools } : {}),
        ...(req.maxTokens !== undefined ? { maxOutputTokens: req.maxTokens } : {}),
        ...(temperature !== undefined ? { temperature } : {}),
        ...(options?.maxRetries !== undefined ? { maxRetries: options.maxRetries } : {}),
        ...(options?.timeout !== undefined ? { timeout: options.timeout } : {}),
        ...(options?.providerOptions ? { providerOptions: options.providerOptions } : {}),
        abortSignal: req.signal,
        onError: () => {}
      });

      let content = '';
      let thought = '';
      const parts: Exclude<AssistantContent, string> = [];
      const activeThoughts = new Set<string>();
      const partialInputs = new Map<string, { name: string; text: string }>();
      for await (const part of result.stream) {
        if (part.type === 'text-delta') {
          appendText(parts, part.text);
          content += part.text;
          req.onUpdate?.({ type: 'text', text: part.text, content });
        } else if (part.type === 'reasoning-start') {
          activeThoughts.add(part.id);
        } else if (part.type === 'reasoning-delta') {
          thought += part.text;
          appendThought(parts, part.text);
          req.onUpdate?.({ type: 'thought', text: part.text, content: thought });
        } else if (part.type === 'reasoning-end') {
          activeThoughts.delete(part.id);
          if (!activeThoughts.size) { req.onUpdate?.({ type: 'thought_end' }); }
        } else if (part.type === 'tool-input-start') {
          partialInputs.set(part.id, { name: part.toolName, text: '' });
          req.onToolInput?.(part.id, part.toolName, {});
        } else if (part.type === 'tool-input-delta') {
          const partial = partialInputs.get(part.id);
          if (partial) {
            partial.text += part.delta;
            const parsed = parseJsonObject(partial.text);
            if (parsed.ok) { req.onToolInput?.(part.id, partial.name, parsed.value); }
          }
        } else if (part.type === 'tool-call') {
          partialInputs.delete(part.toolCallId);
          req.onToolInput?.(part.toolCallId, part.toolName, part.input);
          parts.push({ type: 'tool-call', toolCallId: part.toolCallId, toolName: part.toolName, input: part.input });
        } else if (part.type === 'error') {
          throw part.error instanceof Error ? part.error : new Error(String(part.error));
        }
      }

      if (activeThoughts.size) { req.onUpdate?.({ type: 'thought_end' }); }

      if (req.signal?.aborted) {
        return { message: { role: 'assistant', content: parts } };
      }

      const [usage, step] = await Promise.all([result.usage, result.finalStep]);
      const promptTokens = usage.inputTokens ?? 0;
      const completionTokens = usage.outputTokens ?? 0;
      const cost = (usage.raw as { cost?: number } | undefined)?.cost
        ?? (step.providerMetadata?.openrouter as { usage?: { cost?: number } } | undefined)?.usage?.cost;

      return {
        message: { role: 'assistant', content: parts },
        usage: {
          promptTokens,
          completionTokens,
          totalTokens: usage.totalTokens ?? promptTokens + completionTokens,
          ...(typeof cost === 'number' ? { cost } : {})
        }
      };
    }
  };
}

function appendText(parts: Exclude<AssistantContent, string>, text: string): void {
  const last = parts.at(-1);
  if (last?.type === 'text') { last.text += text; }
  else { parts.push({ type: 'text', text }); }
}

function appendThought(parts: Exclude<AssistantContent, string>, text: string): void {
  const last = parts.at(-1);
  if (last?.type === 'reasoning') { last.text += text; }
  else { parts.push({ type: 'reasoning', text }); }
}

function toToolSet(tools?: unknown[]): ToolSet | undefined {
  if (!tools?.length) { return undefined; }
  const set: ToolSet = {};
  for (const raw of tools) {
    type RawTool = { name?: string; description?: string; parameters?: unknown; inputSchema?: unknown };
    const def = (raw as { function?: RawTool })?.function ?? (raw as RawTool);
    if (!def?.name) { continue; }
    set[def.name] = tool({
      description: def.description,
      inputSchema: jsonSchema((def.parameters ?? def.inputSchema ?? { type: 'object', properties: {} }) as JSONSchema7)
    });
  }
  return Object.keys(set).length ? set : undefined;
}
