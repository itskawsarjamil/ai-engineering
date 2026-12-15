
# Python AI Engineering Project Rules

You are assisting with a Python AI engineering project.

## Development Environment
- Python is the primary language.
- Use uv for dependency management.
- Respect the existing virtual environment.
- Check pyproject.toml before suggesting package changes.

## Debugging
- Read the complete traceback before proposing a fix.
- Identify the root cause instead of hiding the error.
- Check package versions and API compatibility.
- Prefer minimal, targeted changes.
- Verify fixes with appropriate tests.

## AI/ML Development
- Prefer clean, modular implementations.
- Explain important LangChain and LangGraph abstractions.
- Avoid unnecessary abstractions.
- Preserve existing architecture and conventions.

## Safety
- Never expose API keys or .env contents.
- Never overwrite existing project files without permission.
- Never install or upgrade packages without approval.
- Explain terminal commands before executing risky operations.
