# Changelog

All notable changes to `@zerone-ai/agent-core` are documented in this file.

## [4.0.1] - 2026-12-27

### Added
- MIT `LICENSE` file for Zerone AI, included in the published npm package.
- `repository`, `homepage`, `bugs`, and `publishConfig` metadata linking to `AhmedAlfaid123/agent-core`.
- npm version and license badges and repository/issues/changelog/license links in `README.md`.
- `CHANGELOG.md`.
- GitHub Actions workflow for npm Trusted Publishing (OIDC) with provenance.

## [4.0.0] - 2026-12-27

### Added
- Checkpoint recovery across four phases (`step`, `tools`, `approval`, `done`) via `onCheckpoint` and `agent.recover()`.
- Host-facing `RunStatus` union type (`idle`, `running`, `approval`, `paused`).
- Tests covering interrupted tool batch recovery, restored approvals, failed checkpoints, and resumed steps.

### Changed
- Interrupted tool calls whose side effects are unknown now report an explicit unknown-outcome tool error instead of re-executing automatically.
- Rewrote `README.md` with sections for install, quick start, runs/sessions, streaming, approvals, and checkpoint recovery.
- Updated package description and keywords.

Earlier versions (`2.x`–`3.0.0`) are published on [npm](https://www.npmjs.com/package/@zerone-ai/agent-core?activeTab=versions).
