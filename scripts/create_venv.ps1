<#
.SYNOPSIS
    Create QuantDeck's virtual environment using a Python whose MetaTrader5 native
    wheel Windows will actually load.

.DESCRIPTION
    QuantDeck needs the official MetaTrader5 package, which ships a compiled native
    extension built separately for every CPython version. Windows code-integrity
    policies (Smart App Control, WDAC, AppLocker) judge each of those files on its
    own reputation, so the wheel for a brand-new Python release is often blocked
    while the wheel for the previous release is already trusted. The symptom is:

        ImportError: DLL load failed while importing _core:
        An Application Control policy has blocked this file

    Rather than guessing a version, this script builds a throwaway environment for
    each installed Python and keeps the first one where "import MetaTrader5"
    actually succeeds. Nothing about Windows is modified.

    Candidate order: recent releases first, the NEWEST installed release last. The
    wheels are all built in one batch for a given package release, so the newest
    release's _core.<abi>.pyd is the one least likely to have earned a reputation
    yet - and attempting to load it is what makes Windows raise its "Part of this
    app has been blocked" notification. Trying the older releases first usually
    produces a working environment with no notification at all.

    Creating the environment with a bare "python -m venv .venv" is the failure this
    script exists to prevent: on a machine where "python" resolves to the newest
    release, that command produces an environment in which MT5 cannot load.

.PARAMETER PythonVersion
    Pin a version explicitly, for example 3.13. Skips the search entirely.

.PARAMETER VenvPath
    Where to create the environment. Default: <repo root>\.venv

.PARAMETER Force
    Delete an existing environment at VenvPath first.

.PARAMETER SkipRequirements
    Only create the environment and verify MetaTrader5; do not install the rest of
    requirements.txt. Useful for a quick probe.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\create_venv.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\create_venv.ps1 -Force

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\create_venv.ps1 -PythonVersion 3.13
#>

[CmdletBinding()]
param(
    [string]$PythonVersion,
    [string]$VenvPath,
    [switch]$Force,
    [switch]$SkipRequirements
)

# Native tools such as pip and py write progress to stderr. Under
# $ErrorActionPreference = 'Stop' PowerShell 5.1 turns that into a terminating
# NativeCommandError and the command "fails" even when it succeeded, so stderr is
# neutralised here and every step is judged by its exit code instead.
$ErrorActionPreference = 'Continue'
$progressPreference = 'SilentlyContinue'

$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $VenvPath) { $VenvPath = Join-Path $repoRoot '.venv' }
if (-not [System.IO.Path]::IsPathRooted($VenvPath)) {
    $VenvPath = Join-Path $repoRoot $VenvPath
}
$venvPython = Join-Path $VenvPath 'Scripts\python.exe'
$requirements = Join-Path $repoRoot 'requirements.txt'

# The launcher is how this script addresses a specific version, so its absence is
# a hard error rather than something to work around.
$pyLauncher = 'py'
if (-not (Get-Command py -ErrorAction SilentlyContinue)) { $pyLauncher = $null }

# QuantDeck's floor. Older releases are not worth probing at all.
$minimumVersion = [version]'3.11'

function Invoke-Native {
    <# Runs an executable hidden from PowerShell's stderr handling; returns its exit code. #>
    param([string]$Executable, [string[]]$Arguments)

    # Direct invocation, not "cmd /c": cmd's /c quote-stripping heuristic mangles
    # a command line whose first token is quoted and which also carries a
    # redirect, and it exits 2 instead of running anything.
    & $Executable @Arguments 2>$null | Out-Null
    return $LASTEXITCODE
}

function Get-InstalledPythonVersions {
    <# Versions reported by the "py" launcher, newest first. #>
    if (-not $script:pyLauncher) { return @() }

    $lines = & $script:pyLauncher -0p 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $lines) { return @() }

    $found = New-Object System.Collections.ArrayList
    foreach ($line in $lines) {
        $match = [regex]::Match($line, '-V:(\d+\.\d+)')
        if ($match.Success) { [void]$found.Add($match.Groups[1].Value) }
    }
    return @($found | Sort-Object { [version]$_ } -Descending)
}

function Test-VenvLoadsMt5 {
    <#
        Install MetaTrader5 into an environment and try to import it.
        Returns @{ Ok = <bool>; Detail = <captured output> } so the caller can tell
        a policy block apart from an ordinary installation failure.
    #>
    param([string]$Python)

    $install = & $Python -m pip install --quiet --disable-pip-version-check MetaTrader5 2>&1
    if ($LASTEXITCODE -ne 0) {
        return @{ Ok = $false; Detail = (($install | Out-String).Trim()) }
    }

    # Direct invocation, so the quoting is PowerShell's problem (and it gets it
    # right), and nothing has to be written to disk or cleaned up afterwards.
    $probe = & $Python -c 'import MetaTrader5' 2>&1
    $ok = ($LASTEXITCODE -eq 0)
    return @{ Ok = $ok; Detail = (($probe | Out-String).Trim()) }
}

Write-Host "QuantDeck environment setup"
Write-Host "=========================="
Write-Host "Repository : $repoRoot"
Write-Host "Environment: $VenvPath"
Write-Host ""

if (Test-Path -LiteralPath $VenvPath) {
    if (-not $Force) {
        $installed = ''
        if (Test-Path -LiteralPath $venvPython) {
            $installed = (& $venvPython -c "import sys; print(sys.version.split()[0])" 2>$null)
        }
        Write-Host "An environment already exists at $VenvPath (Python $installed)." -ForegroundColor Yellow
        Write-Host "Re-run with -Force to replace it, or use -VenvPath to build elsewhere."
        exit 1
    }
    Write-Host "Removing the existing environment (-Force)..."
    Remove-Item -LiteralPath $VenvPath -Recurse -Force
}

$candidates = @()
if ($PythonVersion) {
    $candidates = @($PythonVersion)
} else {
    if (-not $pyLauncher) {
        Write-Host "The 'py' launcher is not on PATH, so this script cannot select a Python version." -ForegroundColor Red
        Write-Host "Re-run the python.org installer so the launcher is available, or pass -PythonVersion with"
        Write-Host "an interpreter you manage yourself."
        exit 1
    }
    $installedVersions = Get-InstalledPythonVersions
    $supported = @($installedVersions | Where-Object { [version]$_ -ge $minimumVersion })
    if ($supported.Count -eq 0) {
        Write-Host "QuantDeck needs Python $minimumVersion or newer." -ForegroundColor Red
        if ($installedVersions.Count -eq 0) {
            Write-Host "No Python installations were found through the 'py' launcher. Install one:"
        } else {
            Write-Host "Only these are installed: $($installedVersions -join ', '). Install a newer release:"
        }
        Write-Host "  winget install --id Python.Python.3.13 --scope user --silent"
        exit 1
    }

    # Recent releases first, the NEWEST installed release last. MetaTrader5 builds
    # a separate _core.<abi>.pyd for every Python release in one batch, so the
    # newest release's build is the one least likely to have earned the reputation
    # Windows requires. Loading it also makes Windows raise its "Part of this app
    # has been blocked" notification, which is alarming and unnecessary when an
    # older release works.
    if ($supported.Count -gt 1) {
        $candidates = @($supported[1..($supported.Count - 1)]) + @($supported[0])
    } else {
        $candidates = $supported
    }
}

if (-not $pyLauncher) {
    Write-Host "The 'py' launcher is not on PATH; cannot create the environment." -ForegroundColor Red
    exit 1
}

Write-Host "Will try, in order: $($candidates -join ', ')"
Write-Host ""

$working = $null
$blockedAbi = $null
foreach ($candidate in $candidates) {
    Write-Host "Trying Python $candidate..."

    if ((Invoke-Native $pyLauncher @("-V:$candidate", '--version')) -ne 0) {
        Write-Host "  Python $candidate is not usable by the launcher." -ForegroundColor DarkGray
        continue
    }

    if (Test-Path -LiteralPath $VenvPath) {
        Remove-Item -LiteralPath $VenvPath -Recurse -Force
    }

    if ((Invoke-Native $pyLauncher @("-V:$candidate", '-m', 'venv', $VenvPath)) -ne 0) {
        Write-Host "  Could not create the environment with Python $candidate." -ForegroundColor DarkGray
        continue
    }

    $probe = Test-VenvLoadsMt5 -Python $venvPython
    if ($probe.Ok) {
        $working = $candidate
        Write-Host "  MetaTrader5 loads under Python $candidate." -ForegroundColor Green
        break
    }

    Remove-Item -LiteralPath $VenvPath -Recurse -Force

    if ($probe.Detail -match 'blocked this file') {
        $blockedAbi = $candidate
        Write-Host "  MetaTrader5 is blocked under Python $candidate by a Windows code-integrity policy." -ForegroundColor Yellow
        Write-Host "  (This is the file Windows will not load; it is what its security notification referred to.)" -ForegroundColor DarkGray
    } else {
        Write-Host "  MetaTrader5 could not be installed under Python $candidate." -ForegroundColor Yellow
        if ($probe.Detail) { Write-Host "  $($probe.Detail)" -ForegroundColor DarkGray }
    }
}

if (-not $working) {
    Write-Host ""
    Write-Host "No installed Python can load MetaTrader5 on this machine." -ForegroundColor Red
    if ($blockedAbi) {
        Write-Host "Python $blockedAbi was refused by the machine's code-integrity policy: the file is"
        Write-Host "present but Windows will not load it. QuantDeck cannot work around that."
    }
    Write-Host "Options:"
    Write-Host "  * install another Python release and re-run this script:"
    Write-Host "      winget install --id Python.Python.3.13 --scope user --silent"
    Write-Host "  * or review the Troubleshooting section of README.md."
    exit 1
}

if (-not $SkipRequirements) {
    Write-Host ""
    Write-Host "Installing dependencies from requirements.txt..."
    if ((Invoke-Native $venvPython @('-m', 'pip', 'install', '--disable-pip-version-check', '-r', $requirements)) -ne 0) {
        Write-Host "Dependency installation failed." -ForegroundColor Red
        exit 1
    }
    $verify = Test-VenvLoadsMt5 -Python $venvPython
    if (-not $verify.Ok) {
        Write-Host "MetaTrader5 stopped loading after installing the requirements." -ForegroundColor Red
        Write-Host "$($verify.Detail)" -ForegroundColor DarkGray
        exit 1
    }
}

Write-Host ""
Write-Host "Done. Python $working is set up at $VenvPath." -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:"
Write-Host "  copy .env.example .env      # then fill in your broker credentials"
Write-Host "  .\.venv\Scripts\python.exe main.py health"
Write-Host "  .\.venv\Scripts\python.exe main.py sync-history"
