"""Create fictional multi-format files for the local Stage-B demo."""

from pathlib import Path

from outreach_agent.demo_data import demo_files

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIRECTORY = PROJECT_ROOT / "tmp" / "demo-materials"


def create_materials() -> Path:
    """Write five harmless fictional files and return their directory."""

    DEMO_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for item in demo_files():
        (DEMO_DIRECTORY / item.filename).write_bytes(item.content)
    return DEMO_DIRECTORY


if __name__ == "__main__":
    print(create_materials())
