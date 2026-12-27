import { z, type output, type ZodType } from 'zod';
import type {
  AgentTool,
  InterruptRequest,
  Tool,
  ToolContext,
  ToolOutput,
  ToolResult
} from '../types.js';
import { formatZodIssues } from '../utils/parse.js';

const EMPTY_INPUT_SCHEMA = z.object({});
const plainObjectSchema = z.record(z.string(), z.unknown());

export interface ToolConfig<TSchema extends ZodType = typeof EMPTY_INPUT_SCHEMA> {
  name: string;
  description: string;
  input?: TSchema;
  requireApproval?: boolean;
  timeoutMs?: number;
  toFunctionDefinition?: () => unknown;
  execute: (
    input: output<TSchema>,
    context: ToolContext
  ) => Promise<ToolOutput> | ToolOutput;
}

/** Creates a typed `AgentTool` with optional input schema and automatic output normalization. */
export function tool<TSchema extends ZodType = typeof EMPTY_INPUT_SCHEMA>(
  config: ToolConfig<TSchema>
): AgentTool<TSchema> {
  const inputSchema = (config.input ?? EMPTY_INPUT_SCHEMA) as TSchema;
  return {
    name: config.name,
    description: config.description,
    inputSchema,
    requireApproval: config.requireApproval,
    timeoutMs: config.timeoutMs,
    toFunctionDefinition: config.toFunctionDefinition,
    async execute(input, context) {
      return normalizeToolOutput(await config.execute(input, context));
    }
  };
}

/** Normalizes flexible return values from `tool()` handlers into a `ToolResult`. */
function normalizeToolOutput(value: ToolOutput): ToolResult {
  if (
    typeof value === 'object' &&
    value !== null &&
    !Array.isArray(value) &&
    'content' in value &&
    typeof value.content === 'string' &&
    'isError' in value &&
    typeof value.isError === 'boolean'
  ) {
    return value as ToolResult;
  }
  if (value === undefined || value === null) {
    return { content: '', isError: false };
  }
  if (typeof value === 'string') {
    return { content: value, isError: false };
  }
  return { content: JSON.stringify(value) ?? String(value), isError: false };
}

/** Converts a tool's input schema into the JSON Schema exposed to the LLM. */
export function toToolParameters(toolDef: Tool): unknown {
  if (!(toolDef.inputSchema instanceof z.ZodType)) {
    return toolDef.inputSchema;
  }
  const parameters = z.toJSONSchema(toolDef.inputSchema, { io: 'input' });
  if (parameters.type !== 'object') {
    throw new TypeError('Tool inputSchema must describe an object.');
  }
  return parameters;
}

/** Converts registered tools into OpenAI-compatible function-calling definitions. */
export function toToolDefinitions(tools: Map<string, Tool> | Tool[]): unknown[] {
  const list = Array.isArray(tools) ? tools : Array.from(tools.values());
  return list.map(toolDef => (
    toolDef.toFunctionDefinition
      ? toolDef.toFunctionDefinition()
      : {
          type: 'function',
          function: {
            name: toolDef.name,
            description: toolDef.description,
            parameters: toToolParameters(toolDef)
          }
        }
  ));
}

/** Validates tool arguments against Zod schemas and required fields on MCP schemas. */
export async function validateToolInput(
  toolDef: Tool | undefined,
  input: Record<string, unknown>
): Promise<{ ok: true; input: Record<string, unknown> } | { ok: false; error: string }> {
  if (!toolDef) { return { ok: true, input }; }

  if (!(toolDef.inputSchema instanceof z.ZodType)) {
    const missing = findMissingRequiredFields(toolDef.inputSchema, input);
    return missing ? { ok: false, error: missing } : { ok: true, input };
  }

  const parsed = await toolDef.inputSchema.safeParseAsync(input);
  if (!parsed.success) {
    return { ok: false, error: formatZodIssues(parsed.error.issues) };
  }

  const objectCheck = plainObjectSchema.safeParse(parsed.data);
  if (!objectCheck.success) {
    return { ok: false, error: 'The tool input schema must produce an object.' };
  }
  return { ok: true, input: objectCheck.data };
}

function findMissingRequiredFields(
  schema: Record<string, unknown>,
  input: Record<string, unknown>
): string | undefined {
  if (!Array.isArray(schema.required)) { return undefined; }
  const missing = schema.required.filter(
    (key): key is string => typeof key === 'string' && !Object.hasOwn(input, key)
  );
  return missing.length > 0 ? `Missing required field(s): ${missing.join(', ')}` : undefined;
}

/** Builds an approval interrupt descriptor for a gated tool call. */
export function createInterrupt(
  toolCallId: string,
  toolName: string,
  toolInput: Record<string, unknown>
): InterruptRequest {
  return {
    id: toolCallId,
    reason: 'tool_approval',
    toolName,
    toolInput,
    message: `Approval requested before executing tool '${toolName}'`,
    timestamp: Date.now()
  };
}

/** Safely executes a tool with optional timeout and abort propagation. */
export async function dispatchTool(
  toolDef: Tool | undefined,
  toolName: string,
  toolInput: Record<string, unknown>,
  context: ToolContext,
  options?: { signal?: AbortSignal; defaultTimeoutMs?: number }
): Promise<ToolResult> {
  if (!toolDef) {
    return { content: `Tool "${toolName}" not found.`, isError: true };
  }

  const timeoutMs = toolDef.timeoutMs ?? options?.defaultTimeoutMs;
  const parentSignal = options?.signal ?? context.signal;
  if (parentSignal?.aborted) {
    return { content: `Tool "${toolName}" was skipped because execution was aborted.`, isError: true };
  }

  const controller = timeoutMs && timeoutMs > 0 ? new AbortController() : undefined;
  const signal = controller ? controller.signal : parentSignal;

  const onParentAbort = controller ? () => controller.abort(parentSignal?.reason) : undefined;
  if (controller) {
    if (parentSignal?.aborted) { controller.abort(parentSignal.reason); }
    else if (onParentAbort) { parentSignal?.addEventListener('abort', onParentAbort, { once: true }); }
  }

  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const execution = toolDef.execute(toolInput, { ...context, signal });
    if (!controller || !timeoutMs) {
      return await execution;
    }
    const timeoutError = new Error(`Tool "${toolName}" timed out after ${timeoutMs}ms.`);
    const timeoutPromise = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        controller.abort(timeoutError);
        reject(timeoutError);
      }, timeoutMs);
    });
    return await Promise.race([execution, timeoutPromise]);
  } catch (error) {
    return { content: error instanceof Error ? error.message : String(error), isError: true };
  } finally {
    if (timer) { clearTimeout(timer); }
    if (onParentAbort) { parentSignal?.removeEventListener('abort', onParentAbort); }
  }
}
