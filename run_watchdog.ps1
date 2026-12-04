param(
    [string]$HostAddr = "0.0.0.0",
    [int]$Port = 8765,
    [int]$Interval = 30,
    [switch]$AutoLive
)

$ErrorActionPreference = "Continue"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$StorePy = Get-Command python3.12 -ErrorAction SilentlyContinue
if ($StorePy) {
    $PythonExe = $StorePy.Source
} elseif (Test-Path "$env:APPDATA\uv\python\cpython-3.12.16-windows-x86_64-none\python.exe") {
    $PythonExe = "$env:APPDATA\uv\python\cpython-3.12.16-windows-x86_64-none\python.exe"
} else {
    $PythonExe = (Get-Command python -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source)
    if (-not $PythonExe) { $PythonExe = "python" }
}
$LogDir = Join-Path $RootDir "logs\live"
$LogFile = Join-Path $LogDir "watchdog.log"

if (!(Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

function Write-WatchdogLog([string]$Message) {
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    $line = "[$ts] $Message"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

$createdNew = $false
$mutex = New-Object System.Threading.Mutex($true, "Local\AiCryptoLabWatchdog_$Port", [ref]$createdNew)
if (-not $createdNew) {
    Write-WatchdogLog "Another watchdog instance is already running for port $Port. Exiting."
    exit 0
}

try {
    $RestartCount = 0
    while ($true) {
        $RestartCount++
        $argList = @("dashboard_server.py", "--host", $HostAddr, "--port", "$Port", "--interval", "$Interval")
        if ($AutoLive) {
            $argList += "--auto-live"
        }
        Write-WatchdogLog "Starting dashboard_server (attempt #$RestartCount, AutoLive=$AutoLive, Port=$Port)..."
        $proc = Start-Process -FilePath $PythonExe -ArgumentList $argList -WorkingDirectory $RootDir -NoNewWindow -PassThru
        $proc.WaitForExit()
        $code = $proc.ExitCode
        Write-WatchdogLog "dashboard_server exited with code $code. Restarting in 5 seconds..."
        Start-Sleep -Seconds 5
    }
} finally {
    $mutex.ReleaseMutex() | Out-Null
    $mutex.Dispose()
}
