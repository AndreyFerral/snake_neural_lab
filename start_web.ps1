param(
    [string]$BackendHost = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$ForceCpu,
    [switch]$AllowGpu,
    [switch]$NoBrowser,
    [switch]$Detached,
    [switch]$Restart,
    [switch]$CreateShortcutOnly
)

$ErrorActionPreference = "Stop"

# ---- Определение корня проекта ----
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

function Find-ProjectRoot {
    param([string]$StartDir)
    $current = Resolve-Path $StartDir
    while ($current.Drive) {
        if ((Test-Path (Join-Path $current "snake_lab\backend.py")) -and (Test-Path (Join-Path $current "snake_lab\__main__.py"))) {
            return $current.ToString()
        }
        $parent = Split-Path $current -Parent
        if ($parent -eq $current) { break }
        $current = $parent
    }
    throw "Could not find snake_lab\backend.py in any parent directory of $StartDir"
}

$ProjectRoot = Find-ProjectRoot -StartDir $scriptDir
$BackendModuleEntry = Join-Path $ProjectRoot "snake_lab\__main__.py"
$RuntimeDir = Join-Path $ProjectRoot ".runtime"
$PidFile = Join-Path $RuntimeDir "web_backend.pid"
$RestartFlagFile = Join-Path $RuntimeDir "restart_requested.flag"
$Url = "http://${BackendHost}:${Port}"
$HealthUrl = "${Url}/api/health"
$CommandUrl = "${Url}/api/command"

# ---- Кеш Python ----
$script:PythonExecutable = $null
$script:UsePyLauncher = $false

# ---- Функции ----
function Test-PortOpen {
    param([string]$HostName, [int]$TargetPort, [int]$TimeoutMs = 80)
    $client = $null
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $iar = $client.BeginConnect($HostName, $TargetPort, $null, $null)
        if (-not $iar.AsyncWaitHandle.WaitOne($TimeoutMs, $false)) { return $false }
        $client.EndConnect($iar)
        return $true
    } catch {
        return $false
    } finally {
        if ($client) { try { $client.Close() } catch {} }
    }
}

function Test-BackendHealthy {
    param([string]$TargetUrl)
    try {
        $uri = [System.Uri]$TargetUrl
        if (-not (Test-PortOpen -HostName $uri.Host -TargetPort $uri.Port -TimeoutMs 80)) {
            return $false
        }
        $response = Invoke-WebRequest -Uri $TargetUrl -UseBasicParsing -TimeoutSec 1
        return $response.StatusCode -eq 200
    } catch { return $false }
}

function Get-PythonLaunch {
    param(
        [string]$BackendHost,
        [int]$BackendPort,
        [bool]$UseForceCpu,
        [bool]$UseAllowGpu,
        [bool]$OpenBrowser = $false
    )
    $arguments = @("-m", "snake_lab", "--host", $BackendHost, "--port", "$BackendPort")
    if ($UseForceCpu) { $arguments += "--force-cpu" }
    if ($UseAllowGpu) { $arguments += "--allow-gpu" }
    if ($OpenBrowser) { $arguments += "--open-browser" }

    if (-not $script:PythonExecutable) {
        $venvPython = Join-Path $ProjectRoot "venv\Scripts\python.exe"
        if (Test-Path $venvPython) {
            $script:PythonExecutable = $venvPython
            $script:UsePyLauncher = $false
        } else {
            $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
            if ($pythonCmd) {
                $script:PythonExecutable = $pythonCmd.Source
                $script:UsePyLauncher = $false
            } else {
                $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
                if ($pyLauncher) {
                    $script:PythonExecutable = $pyLauncher.Source
                    $script:UsePyLauncher = $true
                } else {
                    throw "Python not found. Install Python or add to PATH."
                }
            }
        }
    }

    $finalArguments = if ($script:UsePyLauncher) { @("-3") + $arguments } else { $arguments }
    return @{ FilePath = $script:PythonExecutable; Arguments = $finalArguments }
}

function Wait-BackendHealthy {
    param([string]$TargetUrl, [int]$Attempts = 60, [int]$DelayMilliseconds = 100)
    for ($i = 0; $i -lt $Attempts; $i++) {
        Start-Sleep -Milliseconds $DelayMilliseconds
        if (Test-BackendHealthy -TargetUrl $TargetUrl) { return $true }
    }
    return $false
}

function Request-BackendRestart { param([string]$TargetUrl)
    $body = @{ type = "restart_server" } | ConvertTo-Json -Compress
    Invoke-WebRequest -Uri $TargetUrl -Method Post -Body $body -ContentType "application/json" -UseBasicParsing -TimeoutSec 1 | Out-Null
}

function Request-BackendShutdown { param([string]$TargetUrl)
    $body = @{ type = "shutdown_server" } | ConvertTo-Json -Compress
    Invoke-WebRequest -Uri $TargetUrl -Method Post -Body $body -ContentType "application/json" -UseBasicParsing -TimeoutSec 1 | Out-Null
}

function Stop-BackendFromPidFile { param([string]$Path)
    $resolvedPath = $Path
    if (-not (Test-Path $resolvedPath)) {
        $parent = Split-Path $Path -Parent
        $leaf = Split-Path $Path -Leaf
        if (-not $leaf.StartsWith(".")) {
            $dotPath = Join-Path $parent ".$leaf"
            if (Test-Path $dotPath) {
                $resolvedPath = $dotPath
            }
        }
    }
    if (-not (Test-Path $resolvedPath)) { return $false }
    $rawPid = Get-Content -Path $resolvedPath -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($rawPid -match '(\d+)') {
        $processId = [int]$Matches[1]
    } else {
        return $false
    }
    $process = Get-Process -Id $processId -ErrorAction SilentlyContinue
    if (-not $process) {
        Remove-Item -LiteralPath $resolvedPath -Force -ErrorAction SilentlyContinue
        return $false
    }
    Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $resolvedPath -Force -ErrorAction SilentlyContinue
    return $true
}

function Ensure-RootShortcut {
    param([string]$RootDir)
    $shortcutPath = Join-Path $RootDir "Запустить Snake Web.lnk"
    $targetPath = Join-Path $PSHOME "powershell.exe"
    $scriptPath = Join-Path $RootDir "start_web.ps1"
    $argsStr = "-NoExit -ExecutionPolicy Bypass -File `"$scriptPath`""
    $iconFile = Join-Path $RootDir "frontend\snake.ico"
    $iconLoc = if (Test-Path $iconFile) { "${iconFile},0" } else { "" }

    $shell = $null
    $shortcut = $null
    try {
        $shell = New-Object -ComObject WScript.Shell
        $needsSave = $true
        if (Test-Path $shortcutPath) {
            $existing = $shell.CreateShortcut($shortcutPath)
            if (
                $existing.TargetPath -eq $targetPath -and
                $existing.Arguments -eq $argsStr -and
                $existing.WorkingDirectory -eq $RootDir -and
                (-not $iconLoc -or $existing.IconLocation -eq $iconLoc)
            ) {
                $needsSave = $false
            }
            [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($existing)
        }
        if ($needsSave) {
            $shortcut = $shell.CreateShortcut($shortcutPath)
            $shortcut.TargetPath = $targetPath
            $shortcut.Arguments = $argsStr
            $shortcut.WorkingDirectory = $RootDir
            if ($iconLoc) {
                $shortcut.IconLocation = $iconLoc
            }
            $shortcut.Save()
        }
    } catch {
        Write-Warning "Could not create root shortcut: $_"
    } finally {
        if ($shortcut) { try { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($shortcut) } catch {} }
        if ($shell) { try { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($shell) } catch {} }
    }
}

# ---- Основная логика ----
if (-not (Test-Path $BackendModuleEntry)) {
    throw "Backend package entry not found: $BackendModuleEntry"
}

Ensure-RootShortcut -RootDir $ProjectRoot
if ($CreateShortcutOnly) {
    return
}

if ($Restart -and (Test-BackendHealthy -TargetUrl $HealthUrl)) {
    Write-Host "Stopping existing backend at $Url"
    try { Request-BackendShutdown -TargetUrl $CommandUrl }
    catch { Stop-BackendFromPidFile -Path $PidFile | Out-Null }

    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Milliseconds 250
        if (-not (Test-BackendHealthy -TargetUrl $HealthUrl)) { break }
    }
    if (Test-BackendHealthy -TargetUrl $HealthUrl) {
        Stop-BackendFromPidFile -Path $PidFile | Out-Null
        Start-Sleep -Milliseconds 200
    }
    Write-Host "Starting a fresh backend in this console."
}
elseif (Test-BackendHealthy -TargetUrl $HealthUrl) {
    Write-Host "Backend already running at $Url"
    if (-not $NoBrowser) { Start-Process $Url | Out-Null }
    return
}

$launch = Get-PythonLaunch -BackendHost $BackendHost -BackendPort $Port -UseForceCpu $ForceCpu.IsPresent -UseAllowGpu $AllowGpu.IsPresent
Write-Host "Starting backend: $($launch.FilePath) $($launch.Arguments -join ' ')"

if ($Detached) {
    if (-not (Test-Path $RuntimeDir)) { New-Item -ItemType Directory -Path $RuntimeDir -Force | Out-Null }
    $process = Start-Process -FilePath $launch.FilePath -ArgumentList $launch.Arguments -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru
    Set-Content -Path $PidFile -Value $process.Id -Encoding ascii

    if (-not (Wait-BackendHealthy -TargetUrl $HealthUrl)) {
        Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
        if (Test-Path $PidFile) { Remove-Item -LiteralPath $PidFile -Force }
        throw "Backend did not become ready at $HealthUrl"
    }
    Write-Host "Backend is ready at $Url"
    if (-not $NoBrowser) { Start-Process $Url | Out-Null }
    Write-Host "Backend is running detached. Closing this console will not stop it."
    return
}

Write-Host "Backend will run in this console. Close this console or press Ctrl+C to stop it."
Push-Location $ProjectRoot
try {
    $isFirstLaunch = $true
    do {
        if (Test-Path $RestartFlagFile) { Remove-Item -LiteralPath $RestartFlagFile -Force -ErrorAction SilentlyContinue }
        $openNow = (-not $NoBrowser) -and $isFirstLaunch
        $isFirstLaunch = $false
        $runLaunch = Get-PythonLaunch -BackendHost $BackendHost -BackendPort $Port -UseForceCpu $ForceCpu.IsPresent -UseAllowGpu $AllowGpu.IsPresent -OpenBrowser $openNow
        $env:SNAKE_RESTART_IN_PARENT = "1"
        & $runLaunch.FilePath @($runLaunch.Arguments)
        $exitCode = $LASTEXITCODE
        Remove-Item Env:SNAKE_RESTART_IN_PARENT -ErrorAction SilentlyContinue
        $restartRequested = ($exitCode -eq 42) -or (Test-Path $RestartFlagFile)
        if ($restartRequested) {
            Remove-Item -LiteralPath $RestartFlagFile -Force -ErrorAction SilentlyContinue
            Write-Host "Backend restart requested. Starting again..."
            Start-Sleep -Milliseconds 300
        }
    } while ($restartRequested)
    if ($exitCode -ne 0) { Write-Host "Backend exited with code $exitCode" }
}
finally {
    Remove-Item Env:SNAKE_RESTART_IN_PARENT -ErrorAction SilentlyContinue
    Pop-Location
}