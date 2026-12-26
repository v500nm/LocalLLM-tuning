import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

const SYNC = join(dirname(fileURLToPath(import.meta.url)), 'sync.mjs');
const run = (...args) => spawnSync(process.execPath, [SYNC, ...args], { encoding: 'utf8' });
const temp = (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'dev-kit-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
};

test('installs, then reports up to date', (t) => {
  const dir = temp(t);
  assert.equal(run('--to', dir).status, 0);
  assert.equal(run('--to', dir, '--check').status, 0);
  for (const f of [
    '.claude/skills/next-step/SKILL.md',
    '.agents/skills/next-step/SKILL.md',
    '.opencode/skills/next-step/SKILL.md',
    '.opencode/commands/next-step.md',
    '.opencode/commands/autopilot.md',
    '.opencode/commands/btw.md',
    '.opencode/commands/clear.md',
    '.opencode/agents/repo-scout.md',
  ]) {
    assert.ok(existsSync(join(dir, f)), f);
  }
  assert.ok(!existsSync(join(dir, '.claude/agents/data-auditor.md')));
});

test('a file from elsewhere blocks the whole install', (t) => {
  const dir = temp(t);
  const own = join(dir, '.claude/agents/repo-scout.md');
  mkdirSync(dirname(own), { recursive: true });
  writeFileSync(own, 'mine');
  assert.equal(run('--to', dir).status, 1);
  assert.equal(readFileSync(own, 'utf8'), 'mine');
  assert.ok(!existsSync(join(dir, '.agents')));
});

test('updates its own stale files', (t) => {
  const dir = temp(t);
  run('--to', dir);
  const f = join(dir, '.claude/agents/repo-scout.md');
  writeFileSync(f, readFileSync(f, 'utf8').replace('Find what', 'Old what'));
  assert.equal(run('--to', dir, '--check').status, 1);
  assert.equal(run('--to', dir).status, 0);
  assert.ok(!readFileSync(f, 'utf8').includes('Old what'));
});

test('rejects a missing folder', () => {
  assert.equal(run('--to', join(tmpdir(), 'dev-kit-does-not-exist')).status, 2);
});
