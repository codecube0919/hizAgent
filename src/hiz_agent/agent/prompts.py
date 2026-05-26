"""Agent prompt helpers."""

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "prompts"


def load_system_prompt(filename: str = "system.txt") -> str:
    """Load the system prompt from the prompts directory."""
    prompt_path = PROMPTS_DIR / filename
    return prompt_path.read_text(encoding="utf-8").strip()
