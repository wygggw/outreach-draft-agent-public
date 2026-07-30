"""Keep the test process independent from each developer's local ``.env``."""

from outreach_agent.config import Settings

# Pytest loads this file before importing test modules. Disabling the dotenv
# source here keeps ``Settings()`` deterministic without changing runtime
# behavior for the application or local development commands.
Settings.model_config["env_file"] = None
