[CmdletBinding()]
param(
    [ValidateRange(1, 1024)][int]$K = 2,
    [ValidateRange(1, 86400)][int]$IntervalSeconds = 180,
    [string]$SessionId = $(if ($env:CODEX_THREAD_ID) { $env:CODEX_THREAD_ID } else { $env:CODEX_SESSION_ID }),
    [ValidateRange(0, 86400)][int]$InitialDelaySeconds = 0,
    [ValidateRange(0, 1048576)][int]$MaxMemoryMiB = 1024,
    [ValidateRange(0, 100)][int]$MaxUtilization = 5,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
if (-not $SessionId) {
    throw 'Pass -SessionId when running outside Codex. Do not use --last to select a session.'
}
$SessionId = ([guid]::Parse($SessionId)).ToString()
$workspacePath = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$watchPath = Join-Path $PSScriptRoot 'watch_idle_gpus.py'
$statePath = Join-Path (Split-Path -Parent $PSScriptRoot) ".gpu-watch\$SessionId"
New-Item -ItemType Directory -Force -Path $statePath | Out-Null
$pythonPath = (Get-Command python -CommandType Application -ErrorAction Stop).Source
# ProcessStartInfo on Windows joins the argument array; quote paths containing spaces.
$watchArguments = @('-X', 'utf8', ('"{0}"' -f $watchPath), 'watch', '-k', $K,
    '--interval', $IntervalSeconds, '--session-id', $SessionId,
    '--workspace', ('"{0}"' -f $workspacePath), '--initial-delay', $InitialDelaySeconds,
    '--max-memory-mib', $MaxMemoryMiB, '--max-utilization', $MaxUtilization)
if ($DryRun) { $watchArguments += '--dry-run' }
$process = Start-Process -FilePath $pythonPath -ArgumentList $watchArguments -WorkingDirectory $workspacePath `
    -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $statePath 'watch.log') `
    -RedirectStandardError (Join-Path $statePath 'watch.stderr.log')
Start-Sleep -Seconds 2
$process.Refresh()
if ($process.HasExited) {
    Get-Content -LiteralPath (Join-Path $statePath 'watch.stderr.log') -ErrorAction SilentlyContinue
    throw "Watcher exited during startup (exit code $($process.ExitCode))."
}
[pscustomobject]@{
    Pid = $process.Id
    SessionId = $SessionId
    RequiredIdleGpus = $K
    IntervalSeconds = $IntervalSeconds
    StateDirectory = $statePath
    StopCommand = "Stop-Process -Id $($process.Id)"
}
