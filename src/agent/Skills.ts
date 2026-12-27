import { z } from 'zod';
import type { AgentSkill } from '../types.js';
import { discoverSkillSources, type SkillSource } from '../skills/loader.js';
import { parseOrThrow } from '../utils/parse.js';

const skillSchema = z.object({
  name: z.string().trim().min(1, 'Skill name cannot be empty.'),
  description: z.string().trim().min(1, 'Skill must have a description.'),
  instructions: z.string().trim().min(1, 'Skill must have instructions.')
});

export interface RegisteredSkill {
  name: string;
  description: string;
  rootDirectory?: string;
  loadInstructions(): Promise<string>;
  readResource?: (path: string) => Promise<string>;
  sourceIdentity: AgentSkill | string;
}

/** Owns skill discovery, metadata, instruction loading, and resources. */
export class SkillRegistry {
  readonly items = new Map<string, RegisteredSkill>();

  register(skill: AgentSkill): void {
    parseOrThrow(skillSchema, skill);
    const existing = this.items.get(skill.name);
    if (existing) {
      if (existing.sourceIdentity === skill) { return; }
      throw new Error(`Skill "${skill.name}" is already registered.`);
    }
    this.items.set(skill.name, this.wrap(skill));
  }

  registerMany(skills: AgentSkill[]): void {
    const names = new Set<string>();
    for (const skill of skills) {
      parseOrThrow(skillSchema, skill);
      if (names.has(skill.name) || this.items.has(skill.name)) {
        throw new Error(`Skill "${skill.name}" is already registered.`);
      }
      names.add(skill.name);
    }
    for (const skill of skills) { this.items.set(skill.name, this.wrap(skill)); }
  }

  remove(skills: AgentSkill[]): void {
    for (const skill of skills) { this.items.delete(skill.name); }
  }

  async registerDir(dir: string): Promise<void> {
    const sources = await this.loadDir(dir);
    for (const skill of sources) {
      const existing = this.items.get(skill.name);
      if (existing && existing.sourceIdentity !== skill.rootDirectory) {
        throw new Error(`Skill "${skill.name}" is already registered.`);
      }
    }
    for (const skill of sources) {
      if (!this.items.has(skill.name)) {
        this.items.set(skill.name, { ...skill, sourceIdentity: skill.rootDirectory });
      }
    }
  }

  async syncDirs(dirs: string[]): Promise<void> {
    const sources = await Promise.all(dirs.map(dir => this.loadDir(dir)));
    const next = new Map<string, RegisteredSkill>();
    for (const [name, skill] of this.items) {
      if (typeof skill.sourceIdentity !== 'string') { next.set(name, skill); }
    }
    for (const group of sources) {
      for (const skill of group) {
        if (next.has(skill.name)) { throw new Error(`Skill "${skill.name}" is already registered.`); }
        next.set(skill.name, { ...skill, sourceIdentity: skill.rootDirectory });
      }
    }
    this.items.clear();
    for (const [name, skill] of next) { this.items.set(name, skill); }
  }

  list(): Array<Pick<AgentSkill, 'name' | 'description'>> {
    return [...this.items.values()].map(({ name, description }) => ({ name, description }));
  }

  async read(name: string, path?: string): Promise<string> {
    const skill = this.items.get(name);
    if (!skill) { throw new Error(`Skill "${name}" is not registered.`); }
    const content = path && path !== 'SKILL.md'
      ? await skill.readResource?.(path)
      : await skill.loadInstructions();
    if (!content) { throw new Error(`Skill "${name}" does not provide the requested resource.`); }
    return content;
  }

  private async loadDir(dir: string): Promise<SkillSource[]> {
    const sources = await discoverSkillSources(dir);
    const names = new Set<string>();
    for (const skill of sources) {
      if (names.has(skill.name)) { throw new Error(`Skill "${skill.name}" is defined more than once in "${dir}".`); }
      names.add(skill.name);
    }
    return sources;
  }

  private wrap(skill: AgentSkill): RegisteredSkill {
    const resources = skill.resources;
    return {
      name: skill.name,
      description: skill.description,
      loadInstructions: async () => skill.instructions,
      readResource: resources
        ? async path => {
            if (!Object.hasOwn(resources, path)) { throw new Error(`Skill resource "${path}" was not found.`); }
            return resources[path];
          }
        : undefined,
      sourceIdentity: skill
    };
  }
}
