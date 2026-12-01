# CORE repository onboarding

Use this procedure for a new repository created from the CORE template, or to bring an existing project into CORE Labs. The goal is to preserve scientific behavior and make maintenance and reproduction easier, not to make every project structurally identical.

## 1. Inventory and baseline

- Establish the source and intended destination, access permissions, current branch and working-tree status. Identify project purpose, maintainers, paper/release status, language, dependency manager, supported hardware and existing test commands.
- Read existing README, agent instructions, license, citation, CI, gitignore, configs, entry points and tests. Inspect Git history/branches/tags/remotes and identify LFS, submodules, releases, integrations and dataset/checkpoint dependencies as applicable.
- Record the baseline commit and run the existing lightweight checks when feasible. Record existing failures separately. Do not execute unknown scripts or install untrusted dependencies without reviewing them.
- Check for credentials, personal or restricted data, unpublished material, third-party licensing constraints and sensitive CI/log outputs. Do not print secret values. If a secret is already tracked, flag rotation/remediation separately; adding gitignore does not remove history.

## 2. Choose the appropriate path

**New repository from template:** Rename the example package and metadata, replace the template README and citation placeholders with verified project details, choose a project-specific environment and tests. Remove example code only when replaced. Do not invent authors, affiliations, results, or licenses.

**Existing project:** Keep its working layout, language, package manager, dependencies, tests, CI and experimental semantics. Merge missing standards into existing files; do not copy template files over real files or add a dummy Python package. Identify proposed breaking changes separately. Use the template as a reference, not a replacement source tree.

## 3. Apply the minimum useful standards

- README: purpose, status, maintainers/contact, installation, minimal usage, paper links if available, reproduction commands and expected outputs, citation and licensing.
- Agent instructions: merge CORE guidance from AGENTS.md with project rules; keep CLAUDE.md compatible with existing Claude-specific instructions. Install both skill entry points and this guide if absent, or reconcile conflicts explicitly.
- Citation: accurate CITATION.cff when details are known; preserve existing citations and DOIs. Mark unresolved metadata as unresolved, not as invented facts.
- License: preserve existing terms; if absent, request a decision from the rights holders. Do not replace a license or choose one automatically.
- Dependencies and tests: retain the existing toolchain; add a lightweight smoke test and suitable CI only where appropriate. Use least-privilege workflow permissions, no secrets in PR logs, and no costly training in default CI.
- Reproducibility: document dataset provenance/version, split protocol, preprocessing, seeds, metrics, configurations, environment/hardware, exact reproduction commands and known limitations. Adapt the CORE checklist rather than forcing specific directory names.
- Repository classification: read the [canonical CORE topic taxonomy](https://github.com/CORE-COgnitive-softwaRE-Labs/.github/blob/main/REPOSITORY-TOPICS.md); inspect existing GitHub repository topics, choose applicable canonical topics, and preserve relevant existing tags. The template itself and general infrastructure are exempt. If authorized, apply missing topics to the verified destination with GitHub's UI or CLI (e.g. `gh repo edit OWNER/REPO --add-topic tabular-learning` for any tabular project, including TFMs). Verify with `gh repo view OWNER/REPO --json repositoryTopics`. If metadata access is unavailable, report the exact missing topics and command as a manual handoff. Do not grant team permissions or change visibility as part of classification.
- Git hygiene: merge ignore rules carefully, preserving intentionally tracked resources. Review diffs for unintended artifacts.

## 4. Prepare an ownership transfer (only if requested)

Standardization and GitHub ownership transfer are separate operations. Prepare an onboarding branch/PR first. If transfer is requested, verify the exact source and destination, authorization from maintainers and rights holders, destination name availability, visibility and repository/organization permissions. Prefer GitHub's native repository transfer when appropriate to preserve the existing repository's history and metadata rather than recreating it from the template.

Before an authorized transfer, review collaborators/teams, protections, GitHub Actions permissions and secrets, webhooks, Pages, LFS, packages, submodules, release assets, deployments, external links and DOI integrations. Identify changes that need manual follow-up. Never perform a transfer, visibility change, destructive migration or history rewrite merely because onboarding was requested.

After an explicitly authorized transfer, verify the new URL, branches/tags, default branch, issues/PRs/releases as applicable, effective access, CI, integrations and repository topics. Confirm applicable public search links after indexing for public repositories. Update local remotes and documentation only where authorized. Retain the old commit identifiers; do not assume redirects or external integrations will remain valid indefinitely.

## 5. Verify and hand off

Run appropriate tests/lint/build and a small reproduction check when feasible. Compare the baseline and final behavior. Review the complete diff; avoid unrelated formatting or reorganizations. Report:

- source and destination (or intended destination), baseline commit and scope;
- standards added or merged, intentional deviations and rationale;
- selected research topics, actual remote metadata verification, and any pending metadata actions;
- exact checks and outcomes (including skipped checks and why);
- remaining risks, metadata gaps, approval/transfer steps and responsible maintainers.

A repository is ready for onboarding review when it has usable documentation, relevant agent instructions, reproducibility guidance and no unresolved unintended changes. This is not equivalent to public-release approval.
