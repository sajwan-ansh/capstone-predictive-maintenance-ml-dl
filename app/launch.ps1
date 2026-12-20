param(
    [Parameter(Mandatory = $true)][string]$ResearchRoot,
    [string]$Python,
    [int]$Port = 8501,
    [switch]$Headless
)
$ErrorActionPreference = 'Stop'
$env:PMA_RESEARCH_ROOT = (Resolve-Path -LiteralPath $ResearchRoot).Path
if (-not $Python) {
    $Python = Join-Path $env:PMA_RESEARCH_ROOT '.venv_fd004_dl\Scripts\python.exe'
}
$Python = (Resolve-Path -LiteralPath $Python).Path
Push-Location -LiteralPath $PSScriptRoot
try {
    $params = @('-B','-m','streamlit','run','app.py','--server.address','127.0.0.1','--server.port',"$Port")
    if ($Headless) { $params += @('--server.headless','true') }
    & $Python @params
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
