import assert from 'node:assert/strict';
import { mkdir, rm, symlink, writeFile } from 'node:fs/promises';
import test from 'node:test';
import { join, resolve } from 'node:path';
import { Agent, discoverSkillSources } from '@zerone-ai/agent-core';
import { tempDir } from './helpers.js';

function skillFile(name, description, instructions) {
  return `---\nname: ${name}\ndescription: ${description}\n---\n\n${instructions}\n`;
}

async function putSkill(root, folder, content) {
  const dir = join(root, folder);
  await mkdir(dir, { recursive: true });
  await writeFile(join(dir, 'SKILL.md'), content, 'utf8');
  return dir;
}

test('discoverSkillSources sorts nested skills and skips dependency and git folders', async t => {
  const root = await tempDir(t);
  await putSkill(root, 'zeta', skillFile('zeta', 'Last skill', 'Zeta instructions'));
  await putSkill(root, 'group/alpha', skillFile('alpha', 'First skill', 'Alpha instructions'));
  await putSkill(root, 'node_modules/fake', skillFile('fake', 'Ignored', 'Ignored body'));
  await putSkill(root, '.git/fake', skillFile('git-fake', 'Ignored', 'Ignored body'));

  const skills = await discoverSkillSources(root);
  assert.deepEqual(skills.map(skill => skill.name), ['alpha', 'zeta']);
  assert.deepEqual(await skills[0].loadInstructions(), 'Alpha instructions');
  assert.deepEqual(await skills[1].loadInstructions(), 'Zeta instructions');
});

test('discoverSkillSources rejects skills linked outside the configured directory', async t => {
  const root = await tempDir(t);
  const outside = await tempDir(t);
  const externalSkill = await putSkill(outside, 'external', skillFile('external', 'External', 'Do not load'));
  try {
    await symlink(externalSkill, join(root, 'linked'), 'junction');
  } catch (error) {
    if (error.code === 'EPERM' || error.code === 'EACCES' || error.code === 'ENOTSUP') {
      t.skip(`Symlink creation is unavailable: ${error.code}`);
      return;
    }
    throw error;
  }

  await assert.rejects(discoverSkillSources(root), /configured skills directory/i);
});

test('discoverSkillSources parses BOM, CRLF, metadata, and deferred instruction edits', async t => {
  const root = await tempDir(t);
  const dir = await putSkill(root, 'research', '\uFEFF---\r\nname: research\r\ndescription: "Read primary sources"\r\n---\r\n\r\nOriginal instructions\r\n');
  const [skill] = await discoverSkillSources(root);

  assert.equal(skill.name, 'research');
  assert.equal(skill.description, 'Read primary sources');
  assert.equal(await skill.loadInstructions(), 'Original instructions');

  await writeFile(join(dir, 'SKILL.md'), skillFile('renamed', 'New description', 'Updated instructions'), 'utf8');
  assert.equal(await skill.loadInstructions(), 'Updated instructions');
  assert.equal(skill.name, 'research');
  assert.equal(skill.description, 'Read primary sources');
});

test('discoverSkillSources returns an empty list when no skills exist', async t => {
  assert.deepEqual(await discoverSkillSources(await tempDir(t)), []);
});

test('discoverSkillSources requires an existing directory', async t => {
  const root = await tempDir(t);
  const file = join(root, 'not-a-directory.txt');
  await writeFile(file, 'text', 'utf8');
  await assert.rejects(discoverSkillSources(file), /not a directory/i);
});

test('discoverSkillSources reports invalid skill files clearly', async t => {
  const cases = [
    ['missing frontmatter', '# Skill\nInstructions', /must start with YAML frontmatter/i],
    ['invalid YAML', '---\nname: [broken\ndescription: desc\n---\n\nInstructions', /invalid YAML frontmatter/i],
    ['non-mapping metadata', '---\n- value\n---\n\nInstructions', /must be a YAML mapping/i],
    ['missing name', '---\ndescription: desc\n---\n\nInstructions', /non-empty string "name"/i],
    ['blank description', '---\nname: skill\ndescription: " "\n---\n\nInstructions', /non-empty string "description"/i],
    ['empty body', '---\nname: skill\ndescription: desc\n---\n\n', /no instructions/i]
  ];

  for (const [name, content, error] of cases) {
    await t.test(name, async child => {
      const root = await tempDir(child);
      await putSkill(root, 'skill', content);
      await assert.rejects(discoverSkillSources(root), error);
    });
  }
});

test('skill resources allow files inside the skill and reject paths outside it', async t => {
  const root = await tempDir(t);
  const dir = await putSkill(root, 'research', skillFile('research', 'Research', 'Instructions'));
  await mkdir(join(dir, 'references'));
  await writeFile(join(dir, 'references', 'sources.md'), 'Primary sources', 'utf8');
  await writeFile(join(root, 'outside.md'), 'Outside', 'utf8');
  const [skill] = await discoverSkillSources(root);

  assert.equal(await skill.readResource('references/sources.md'), 'Primary sources');
  await assert.rejects(skill.readResource('../outside.md'), /cannot leave its skill directory/i);
  await assert.rejects(skill.readResource(resolve(root, 'outside.md')), /non-empty relative path/i);
  await assert.rejects(skill.readResource('references'), /must point to a file/i);
});

test('skill resources reject symlinks that resolve outside the skill folder', async t => {
  const root = await tempDir(t);
  const dir = await putSkill(root, 'research', skillFile('research', 'Research', 'Instructions'));
  const outside = join(root, 'outside');
  await mkdir(outside);
  await writeFile(join(outside, 'secret.md'), 'Secret', 'utf8');
  try {
    await symlink(outside, join(dir, 'external'), 'junction');
  } catch (error) {
    if (error.code === 'EPERM' || error.code === 'EACCES' || error.code === 'ENOTSUP') {
      t.skip(`Symlink creation is unavailable: ${error.code}`);
      return;
    }
    throw error;
  }
  const [skill] = await discoverSkillSources(root);

  await assert.rejects(skill.readResource('external/secret.md'), /cannot leave its skill directory/i);
});

test('duplicate skill names in a directory fail discovery registration before partial registration', async t => {
  const root = await tempDir(t);
  await putSkill(root, 'one', skillFile('same', 'One', 'First'));
  await putSkill(root, 'two', skillFile('same', 'Two', 'Second'));
  const agent = new Agent();
  await assert.rejects(agent.registerSkillsDir(root), /defined more than once/i);

  let definitions;
  await agent.run({
    goal: 'test',
    model: 'test',
    llm: async request => {
      definitions = request.tools;
      return { content: 'done' };
    }
  });
  assert.equal(definitions, undefined);
});

test('agent.reloadSkills() captures added and removed directory skills while keeping inline skills', async t => {
  const root = await tempDir(t);
  await putSkill(root, 'alpha', skillFile('alpha', 'Alpha skill', 'Use alpha.'));
  const prompts = [];
  const toolSets = [];

  const agent = new Agent({
    model: 'test',
    skillsDir: root,
    skills: [{ name: 'inline', description: 'Inline skill', instructions: 'Always available.' }],
    llm: async request => {
      prompts.push(request.systemPrompt);
      toolSets.push(request.tools?.map(tool => tool.function.name) ?? []);
      return { content: 'ok' };
    }
  });

  await agent.run('Run 1');
  assert.match(prompts[0], /alpha/);
  assert.match(prompts[0], /inline/);
  assert.deepEqual(toolSets[0], []);
  assert.deepEqual((await agent.listSkills()).map(skill => skill.name).sort(), ['alpha', 'inline']);

  await putSkill(root, 'beta', skillFile('beta', 'Beta skill', 'Use beta.'));
  await rm(join(root, 'alpha'), { recursive: true, force: true });
  await agent.reloadSkills();

  await agent.run('Run 2');
  assert.doesNotMatch(prompts[1], /alpha/);
  assert.match(prompts[1], /beta/);
  assert.match(prompts[1], /inline/);
  assert.deepEqual((await agent.listSkills()).map(skill => skill.name).sort(), ['beta', 'inline']);

  await agent.reloadSkills(null);
  await agent.run('Run 3');
  assert.doesNotMatch(prompts[2], /beta/);
  assert.match(prompts[2], /inline/);
  assert.deepEqual((await agent.listSkills()).map(skill => skill.name), ['inline']);
});
