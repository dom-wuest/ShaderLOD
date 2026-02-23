# Contributing

## Development Setup

1. Install [uv](https://docs.astral.sh/uv/).
2. Run:
   ```bash
   uv run tools/setup.py
   ```

This script does the following:
- installs project dependencies (including the `dev` group),
- installs Git hooks from `.pre-commit-config.yaml` via `prek`,
- installs `nbstripout` Git filters using `.gitattributes`,
- creates `CHANGELOG.md` if it does not exist.

## Code Quality Checks

Hooks run automatically on commit:
- `ruff-format --check` for Python formatting,
- `nbstripout` for notebook output stripping,
- `commitizen` for commit message validation (`commit-msg` hook).

Run hooks manually on all files:
```bash
uv run --group dev prek run --all-files
```

## Conventional Commits

Use [Conventional Commits](https://www.conventionalcommits.org/) for all commit messages.

Examples:
- `feat(renderer): add headless benchmark mode`
- `fix(training): handle zero-sized batch safely`
- `docs: update setup instructions`
- `chore: bump dependencies`

Breaking changes:
- use `!` after type or scope, for example `feat(api)!: change output schema`
- include `BREAKING CHANGE:` in the commit body when needed.

## Versioning And Changelog

Commitizen is configured in `pyproject.toml` and updates `CHANGELOG.md` on version bumps.

Using project environment:
```bash
uv run --group dev cz bump
```

Recommended global installation:
```bash
uv tool install commitizen
```
Then use:
```bash
cz bump
```

## Notebook Output Handling

Notebook outputs are stripped through `nbstripout` during commits and via Git filters (`.gitattributes`).

If you need to re-install filters manually:
```bash
uv run --group dev nbstripout --install --attributes .gitattributes
```
