param(
    [int]$Port = 8501,
    [switch]$SkipTests,
    [switch]$TestOnly,
    [switch]$Headless
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$argsList = @("$scriptDir\run.py", "--port", "$Port")

if ($SkipTests) { $argsList += "--skip-tests" }
if ($TestOnly)  { $argsList += "--test-only" }
if ($Headless)  { $argsList += "--headless" }

& python @argsList
exit $LASTEXITCODE
