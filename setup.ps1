# optimizer setup (Windows PowerShell): the from-clone front door.
#
#   git clone https://github.com/SilvioBaratto/optimizer; cd optimizer
#   powershell -File setup.ps1
#
# Razor-thin funnel — no logic lives here. It ensures uv, installs the `portopt`
# CLI from THIS checkout (the `ingestion` member provides the `portopt` dist; not
# PyPI), sets OPTIMIZER_REPO so the out-of-repo tool venv can still locate the
# checkout, then hands off to the tested core `portopt setup` with args.
$ErrorActionPreference = "Stop"

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:OPTIMIZER_REPO = $here

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv (Astral)..."
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
}

# uv drops tool executables in ~/.local/bin. astral's installer only edits the
# registry PATH, so this session would not see a fresh uv or the portopt shim, and a
# uv that was already installed does not imply the directory is on PATH either.
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"

Set-Location $here
Write-Host "Installing the portopt CLI from this checkout..."
# --force: the tool's `optimizer` executable collides with the optimizer file an older
# setup left in ~/.local/bin, and uv will not overwrite a file it does not own.
uv tool install --reinstall --force --from ./ingestion portopt
# A native command's non-zero exit is not an exception even under "Stop"; without this
# a failed install would fall through and launch whatever portopt is already on PATH.
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

portopt setup @args
