$ErrorActionPreference = "Stop"

$ScriptDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$AgentDirectory = Split-Path -Parent $ScriptDirectory

Set-Location -LiteralPath $AgentDirectory
uv run python -m scripts.check_quality_gate
if ($LASTEXITCODE -ne 0) {
    throw "Deployment blocked because the final quality gate did not pass."
}

docker compose config --quiet
if ($LASTEXITCODE -ne 0) {
    throw "Deployment blocked because the Compose configuration is invalid."
}

docker compose up --detach --build
if ($LASTEXITCODE -ne 0) {
    throw "Docker Compose deployment failed."
}
