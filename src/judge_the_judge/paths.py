from pathlib import Path

# src/judge_the_judge/paths.py -> parents[2] is the project root.
# Valid because the project is installed in editable mode (uv's default),
# so the package runs from this source tree.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = PROJECT_ROOT / "configs"
MODELS_CONFIG_PATH = CONFIG_DIR / "models.yaml"
ROSTER_PATH = CONFIG_DIR / "roster.yaml"

CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "responses.db"
