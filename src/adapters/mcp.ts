import { Client, SSEClientTransport, StreamableHTTPClientTransport } from '@modelcontextprotocol/client';
import { StdioClientTransport, type StdioServerParameters } from '@modelcontextprotocol/client/stdio';
import { z } from 'zod';
import type { McpTool, McpToolSchema } from '../types.js';
import { parseOrThrow } from '../utils/parse.js';

const mcpArgsSchema = z.record(z.string(), z.unknown(), {
  error: 'MCP tool arguments must be a JSON object.'
});
const commandSchema = z.string().trim().min(1, 'MCP stdio command cannot be empty.');
const urlSchema = z.union([z.string().trim().min(1), z.instanceof(URL)]);

/** MCP tool result fields consumed by the adapter. */
export interface McpCallResult {
  content: Array<{
    type: string;
    text?: string;
    mimeType?: string;
    uri?: string;
    resource?: { uri?: string; text?: string; mimeType?: string };
  }>;
  isError?: boolean;
  structuredContent?: unknown;
}

/** Minimal client interface required to discover and invoke MCP tools. */
export interface McpToolClient {
  listTools(): Promise<{ tools: McpToolSchema[] }>;
  callTool(
    params: { name: string; arguments?: Record<string, unknown> },
    options?: { signal?: AbortSignal }
  ): Promise<McpCallResult>;
}

/** Connected MCP client wrapper exposing an explicit teardown method. */
export interface ConnectedMcpClient extends McpToolClient {
  close(): Promise<void>;
}

export interface McpRemoteConfig {
  url: string | URL;
  transport?: 'streamable-http' | 'sse';
  headers?: Record<string, string>;
}

export type McpServerConfig = StdioServerParameters | McpRemoteConfig;

/** Naming and approval settings for adapted MCP tools. */
export interface McpToolOptions {
  namespace?: string;
  requireApproval?: boolean;
  timeoutMs?: number;
}

export type McpRegistration = ({ client: McpToolClient } | McpServerConfig) & McpToolOptions;

/** Connects to a stdio or HTTP/SSE MCP server via `@modelcontextprotocol/client`. */
export async function connectMcpServer(config: McpServerConfig): Promise<ConnectedMcpClient> {
  let transport;
  if ('command' in config) {
    transport = new StdioClientTransport({
      ...config,
      command: parseOrThrow(commandSchema, config.command)
    });
  } else {
    const rawUrl = parseOrThrow(urlSchema, config.url);
    const url = rawUrl instanceof URL ? rawUrl : new URL(rawUrl);
    const opts = config.headers ? { requestInit: { headers: config.headers } } : undefined;
    transport = config.transport === 'sse'
      ? new SSEClientTransport(url, opts)
      : new StreamableHTTPClientTransport(url, opts);
  }

  const client = new Client({ name: 'zerone-agent-core', version: '4.0.0' });
  try {
    await client.connect(transport);
  } catch (error) {
    await client.close().catch(() => {});
    throw error;
  }

  return {
    listTools: async () => {
      const result = await client.listTools();
      return {
        tools: result.tools.map(item => ({
          name: item.name,
          description: item.description,
          inputSchema: item.inputSchema as Record<string, unknown>
        }))
      };
    },
    callTool: (params, options) => client.callTool(params, options) as Promise<McpCallResult>,
    close: () => client.close()
  };
}

/** Converts a raw MCP tool schema into a callable `McpTool`. */
export function adaptMcpTool(
  schema: McpToolSchema,
  execute: McpTool['execute'],
  options?: McpToolOptions
): McpTool {
  const namespace = options?.namespace?.trim();
  if (options?.namespace !== undefined && !namespace) {
    throw new Error('MCP tool namespace cannot be empty.');
  }
  if (!schema.name.trim()) {
    throw new Error('MCP tool name cannot be empty.');
  }

  return {
    name: namespace ? `${namespace}__${schema.name}` : schema.name,
    description: schema.description || '',
    inputSchema: schema.inputSchema,
    requireApproval: options?.requireApproval,
    timeoutMs: options?.timeoutMs,
    execute
  };
}

/** Discovers tools from a connected MCP client and adapts them for an `Agent`. */
export async function createMcpTools(
  client: McpToolClient,
  options?: McpToolOptions
): Promise<McpTool[]> {
  const { tools } = await client.listTools();
  const names = new Set<string>();

  return tools.map(schema => {
    if (names.has(schema.name)) {
      throw new Error(`MCP server returned duplicate tool name "${schema.name}".`);
    }
    names.add(schema.name);

    return adaptMcpTool(
      schema,
      async (input, context) => {
        const result = await client.callTool(
          { name: schema.name, arguments: parseOrThrow(mcpArgsSchema, input) },
          context.signal ? { signal: context.signal } : undefined
        );
        return { content: formatMcpCallResult(result), isError: result.isError === true };
      },
      options
    );
  });
}

function formatMcpCallResult(result: McpCallResult): string {
  const parts = result.content.map(block => {
    if (block.type === 'text') { return block.text || ''; }
    if (block.type === 'resource_link' && block.uri) { return `[MCP resource: ${block.uri}]`; }
    if (block.type === 'resource' && block.resource?.text !== undefined) { return block.resource.text; }
    if (block.type === 'resource' && block.resource?.uri) { return `[MCP resource: ${block.resource.uri}]`; }
    return `[MCP ${block.type} content${block.mimeType ? ` (${block.mimeType})` : ''}]`;
  }).filter(Boolean);

  if (result.structuredContent !== undefined) {
    const structured = JSON.stringify(result.structuredContent);
    if (structured !== undefined) { parts.push(`Structured output: ${structured}`); }
  }

  const content = parts.join('\n');
  if (result.isError) {
    return content ? `MCP tool reported an error:\n${content}` : 'MCP tool returned an error.';
  }
  return content;
}
