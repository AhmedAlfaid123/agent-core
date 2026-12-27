import { jsonrepair } from 'jsonrepair';
import { z, type ZodType } from 'zod';

const jsonObjectSchema = z.record(z.string(), z.unknown());

/** Parses any JSON value, falling back to `jsonrepair` for fenced or malformed model output. */
export function parseJsonValue(raw: string): unknown {
  try {
    return JSON.parse(raw);
  } catch {
    return JSON.parse(jsonrepair(raw));
  }
}

/** Parses LLM tool-call arguments into a plain JSON object using `jsonrepair` and Zod. */
export function parseJsonObject(
  raw: string
): { ok: true; value: Record<string, unknown> } | { ok: false; error: string } {
  if (!raw.trim()) { return { ok: true, value: {} }; }

  try {
    const parsed = jsonObjectSchema.safeParse(parseJsonValue(raw));
    if (!parsed.success) {
      return { ok: false, error: 'Arguments must decode to a JSON object.' };
    }
    return { ok: true, value: parsed.data };
  } catch (error) {
    return { ok: false, error: error instanceof Error ? error.message : String(error) };
  }
}

/** Formats Zod validation issues into a readable semicolon-separated summary. */
export function formatZodIssues(
  issues: ReadonlyArray<{ path: readonly PropertyKey[]; message: string }>,
  fallback = 'input'
): string {
  return issues
    .map(issue => `${issue.path.map(String).join('.') || fallback}: ${issue.message}`)
    .join('; ');
}

/** Validates `value` against a Zod schema and throws `ErrorCtor` with formatted issues on failure. */
export function parseOrThrow<T>(
  schema: ZodType<T>,
  value: unknown,
  ErrorCtor: new (message: string) => Error = Error
): T {
  const parsed = schema.safeParse(value);
  if (parsed.success) { return parsed.data; }
  throw new ErrorCtor(formatZodIssues(parsed.error.issues));
}
