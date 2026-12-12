# ECC (everything-claude-code) — curated project install

Source: https://github.com/affaan-m/everything-claude-code @ 4adeee6 (v2.2.3), MIT (see rules/ecc/LICENSE-ECC).
Copied by hand instead of the installer (which planned 755 files incl. ~20 languages' rules). No hook runtime.

- **agents/**: planner, architect, code-reviewer, python-reviewer, tdd-guide, mle-reviewer, pytorch-build-resolver,
  security-reviewer, silent-failure-hunter, spec-miner, docs-lookup, refactor-cleaner, doc-updater, performance-optimizer
- **skills/**: python-patterns, python-testing, tdd-workflow, eval-harness, verification-loop, mcp-server-patterns,
  pytorch-patterns, mle-workflow, deep-research, search-first, scientific-thinking-scholar-evaluation,
  cost-aware-llm-pipeline, git-workflow, security-review, research-ops
- **commands/**: ecc-plan (was /plan), ecc-code-review (was /code-review), python-review, test-coverage, build-fix,
  checkpoint, save-session, resume-session, refactor-clean, update-docs
- **rules/ecc/**: common/*, python/* (minus fastapi)

Notes: eval-harness and tdd-workflow mention optional ECC node scripts (not installed); skip those steps.
To add more, clone the repo and copy from agents/, skills/, commands/.
