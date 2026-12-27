import { readFile, realpath, stat } from 'node:fs/promises';
import { isAbsolute, relative, resolve, sep } from 'node:path';
import fg from 'fast-glob';
import matter from 'gray-matter';
import { z } from 'zod';

/** Metadata and deferred file access for a discovered skill. */
export interface SkillSource {
  name: string;
  description: string;
  rootDirectory: string;
  loadInstructions(): Promise<string>;
  readResource(relativePath: string): Promise<string>;
}

const frontmatterSchema = z.object({
  name: z.string().trim().min(1),
  description: z.string().trim().min(1)
});

/** Discovers Agent Skills folders while keeping instruction bodies out of the model context. */
export async function discoverSkillSources(dir: string): Promise<SkillSource[]> {
  const rootDir = await realpath(resolve(dir));
  const stats = await stat(rootDir);
  if (!stats.isDirectory()) {
    throw new Error(`Skill source "${dir}" is not a directory.`);
  }

  const files = (await fg('**/SKILL.md', {
    cwd: rootDir,
    caseSensitiveMatch: false,
    dot: true,
    absolute: true,
    onlyFiles: true,
    ignore: ['**/node_modules/**', '**/.git/**']
  })).sort((a, b) => a.localeCompare(b));
  if (files.length === 0) { return []; }

  const skills = await Promise.all(files.map(async file => {
    const skillDir = await realpath(resolve(file, '..'));
    assertInside(rootDir, skillDir, 'configured skills directory');
    const skillFile = await realpath(file);
    assertInside(rootDir, skillFile, 'configured skills directory');
    const parsed = parseSkill(await readFile(skillFile, 'utf8'), file);

    return {
      name: parsed.name,
      description: parsed.description,
      rootDirectory: skillDir,
      loadInstructions: async () => parseSkill(await readFile(skillFile, 'utf8'), file).instructions,
      readResource: async (relPath: string) => readFile(await resolveResource(skillDir, relPath), 'utf8')
    };
  }));

  return skills.sort((a, b) => a.name.localeCompare(b.name));
}

async function resolveResource(skillDir: string, relPath: string): Promise<string> {
  if (!relPath.trim() || isAbsolute(relPath)) {
    throw new Error('Skill file path must be a non-empty relative path.');
  }

  const candidate = resolve(skillDir, relPath);
  assertInside(skillDir, candidate);

  const filePath = await realpath(candidate);
  assertInside(skillDir, filePath);

  const fileStats = await stat(filePath);
  if (!fileStats.isFile()) {
    throw new Error('Skill resource path must point to a file.');
  }
  return filePath;
}

function assertInside(rootDir: string, targetPath: string, boundary = 'skill directory'): void {
  const rel = relative(rootDir, targetPath);
  if (rel === '..' || rel.startsWith(`..${sep}`) || isAbsolute(rel)) {
    throw new Error(`Skill file path cannot leave its ${boundary}.`);
  }
}

function parseSkill(content: string, filePath: string) {
  const source = content.replace(/^\uFEFF/, '');
  let raw: matter.GrayMatterFile<string>;
  try {
    raw = matter(source);
  } catch (err) {
    const details = err instanceof Error ? err.message : String(err);
    throw new Error(`Skill file "${filePath}" has invalid YAML frontmatter: ${details}`);
  }

  if (!raw.matter && raw.content === source) {
    throw new Error(`Skill file "${filePath}" must start with YAML frontmatter.`);
  }

  const parsed = frontmatterSchema.safeParse(raw.data);
  if (!parsed.success) {
    const issue = parsed.error.issues[0];
    if (!issue || issue.path.length === 0) {
      throw new Error(`Skill file "${filePath}" frontmatter must be a YAML mapping.`);
    }
    throw new Error(`Skill file "${filePath}" must have a non-empty string "${String(issue.path[0])}" field in its frontmatter.`);
  }

  const instructions = raw.content.trim();
  if (!instructions) {
    throw new Error(`Skill file "${filePath}" has no instructions after its frontmatter.`);
  }

  return { ...parsed.data, instructions };
}
