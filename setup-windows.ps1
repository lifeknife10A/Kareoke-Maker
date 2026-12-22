param(
    [switch]$SkipModelDownloads
)

$ErrorActionPreference = "Stop"
$projectDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectDirectory

function Refresh-ProcessPath {
    $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$machinePath;$userPath"
}

function Install-WingetPackageIfMissing {
    param(
        [string]$CommandName,
        [string]$PackageIdentifier
    )

    if (Get-Command $CommandName -ErrorAction SilentlyContinue) {
        return
    }
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "winget is required to install $CommandName automatically."
    }

    Write-Host "Installing $CommandName..."
    winget install --exact --id $PackageIdentifier `
        --accept-package-agreements --accept-source-agreements
    Refresh-ProcessPath
}

Install-WingetPackageIfMissing `
    -CommandName "py" `
    -PackageIdentifier "Python.Python.3.12"
Install-WingetPackageIfMissing `
    -CommandName "ffmpeg" `
    -PackageIdentifier "Gyan.FFmpeg"
Install-WingetPackageIfMissing `
    -CommandName "node" `
    -PackageIdentifier "OpenJS.NodeJS.LTS"
Install-WingetPackageIfMissing `
    -CommandName "git" `
    -PackageIdentifier "Git.Git"

Write-Host "Creating the main Python environment..."
py -3.12 -m venv .venv
$mainPython = Join-Path $projectDirectory ".venv\Scripts\python.exe"
& $mainPython -m pip install --upgrade pip
& $mainPython -m pip install -r requirements-windows.txt

Write-Host "Creating the lyric-timing environment..."
py -3.12 -m venv .timing-venv
$timingPython = Join-Path `
    $projectDirectory `
    ".timing-venv\Scripts\python.exe"
& $timingPython -m pip install --upgrade pip
& $timingPython -m pip install `
    -r "prototypes\phase2-karaoke\timing-requirements.txt"

$modelDirectory = Join-Path $projectDirectory ".model-cache\melband-roformer"
$whisperDirectory = Join-Path $projectDirectory ".model-cache\whisper"
New-Item -ItemType Directory -Force -Path $modelDirectory | Out-Null
New-Item -ItemType Directory -Force -Path $whisperDirectory | Out-Null

if (-not $SkipModelDownloads) {
    Write-Host "Downloading the primary and secondary RoFormer models..."
    $modelDownloader = Join-Path `
        $projectDirectory `
        ".venv\Scripts\melband-roformer-download.exe"
    & $modelDownloader `
        --output-dir $modelDirectory `
        --model "melband-roformer-kim-vocals" `
        --model "roformer-model-melband-roformer-deux-by-becruily"

    Write-Host "Downloading the Whisper small model..."
    $env:KAREOKE_WHISPER_DIRECTORY = $whisperDirectory
    $whisperDownloadCode = (
        "import os; import stable_whisper; " +
        "stable_whisper.load_model(" +
        "'small', download_root=" +
        "os.environ['KAREOKE_WHISPER_DIRECTORY'])"
    )
    & $timingPython -c $whisperDownloadCode
    Remove-Item Env:KAREOKE_WHISPER_DIRECTORY
}

$commandDirectory = Join-Path $projectDirectory "bin"
$currentUserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$userPathParts = @($currentUserPath -split ";" | Where-Object { $_ })
if ($userPathParts -notcontains $commandDirectory) {
    $updatedUserPath = ($userPathParts + $commandDirectory) -join ";"
    [Environment]::SetEnvironmentVariable(
        "Path",
        $updatedUserPath,
        "User"
    )
}
$env:Path = "$commandDirectory;$env:Path"

Write-Host "Running Windows compatibility checks..."
if ($SkipModelDownloads) {
    & $mainPython "scripts\platform_smoke_test.py" --skip-models
}
else {
    & $mainPython "scripts\platform_smoke_test.py"
}
& $mainPython -m unittest discover `
    -s "prototypes\phase2-karaoke" `
    -p "test_*.py"
Push-Location "scripts"
try {
    & $mainPython -m unittest `
        "test_kareoke.py" `
        "test_kareoke_video.py" "test_v2.py"
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "Windows setup completed."
Write-Host "Open a new terminal, then run:"
Write-Host 'kareoke-video "https://www.youtube.com/watch?v=VIDEO_ID"'
Write-Host ""
Write-Host (
    "This laptop uses CPU processing. Keep the Windows page file " +
    "set to System managed."
)
