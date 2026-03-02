# Contributing

## Development Setup

1. Install [uv](https://docs.astral.sh/uv/).
2. Install runtime dependencies:
   ```bash
   uv sync
   ```
3. Install additional developer dependencies and Git hooks:
   ```bash
   uv run tools/setup.py
   ```

This script does the following:
- installs the `dev` dependency group,
- installs Git hooks from `.pre-commit-config.yaml` via `prek`,
- installs `nbstripout` Git filters using `.gitattributes`,
- creates `CHANGELOG.md` if it does not exist.

Dependency model:
- normal/runtime dependencies are listed in `[project.dependencies]` in `pyproject.toml`,
- additional developer tooling is listed in `[dependency-groups].dev`.

## Global Tool Installation (Optional, Recommended)

You can run frequently used tools globally with `uv tool`.

Examples:
```bash
uv tool install commitizen 
uv tool install ruff 
uv tool install nbstripout
```

Then you can use commands directly, without `uv run --group dev` prefix.

## VS Code Workspace

Use the workspace file for your OS so VS Code picks the project environment automatically:
- Windows: `project.windows.code-workspace`
- Linux: `project.linux.code-workspace`

Recommended extensions:
- Python (`ms-python.python`)
- Slang language (`shader-slang.slang-language-extension`)
- Ruff (`charliermarsh.ruff`)

## Code Quality Checks

Hooks run automatically on commit:
- `ruff format --check` for Python formatting,
- `nbstripout` for notebook output stripping,
- `commitizen` for commit message validation (`commit-msg` hook).

Run hooks manually on all files:
```bash
prek run --all-files
```

Format checks locally (without committing):
```bash
ruff format --check .
```

## Conventional Commits

Use [Conventional Commits](https://www.conventionalcommits.org/) for all commit messages, following the [Angular commit message guidelines](https://github.com/angular/angular/blob/main/contributing-docs/commit-message-guidelines.md).

Format:

```text
<type>(<scope>): <subject>

<body>

<footer>
```

Rules:
- `type` must be one of the supported types listed below.
- `scope` is optional and should describe the affected module or area.
- `subject` should be imperative, concise, and without a trailing period.
- Use the body to explain motivation and behavior changes when useful.
- Use the footer for references and breaking-change notes.

Supported types:

| Type | Description |
| --- | --- |
| `feat` | A new feature. |
| `fix` | A bug fix. |
| `docs` | Documentation-only changes. |
| `style` | Formatting/style changes with no code behavior change (e.g., whitespace). |
| `refactor` | Code change that is neither a feature nor a fix. |
| `perf` | Code change that improves performance. |
| `test` | Adding or correcting tests. |
| `build` | Build system or external dependency changes. |
| `ci` | CI configuration and pipeline changes. |
| `chore` | Other maintenance changes not covered above. |
| `revert` | Reverts a previous commit. |

Examples:
- `feat(renderer): add headless benchmark mode`
- `fix(training): handle zero-sized batch safely`
- `docs: update setup instructions`
- Commit with body:
  ```text
  feat(dataset): add shader metadata cache

  Cache parsed metadata in memory to avoid repeated JSON reads during batch preparation.
  ```
- Breaking change:
  ```text
  feat(api)!: rename shader_id to shader_key

  BREAKING CHANGE: The public dataset API now exposes `shader_key` instead of `shader_id`.
  ```

This format is enforced by Commitizen via the `commit-msg` hook.
## Versioning And Changelog

Commitizen is configured in `pyproject.toml` and updates `CHANGELOG.md` on version bumps. To create a new version, run:

```bash
cz bump
```

## Notebook Output Handling

Notebook outputs are stripped through `nbstripout` during commits and via Git filters (`.gitattributes`).

If you need to re-install filters manually:
```bash
nbstripout --install --attributes .gitattributes
```
