@echo off
rem optimizer setup (Windows cmd.exe): the from-clone front door.
rem
rem   git clone https://github.com/SilvioBaratto/optimizer && cd optimizer
rem   setup.cmd
rem
rem Razor-thin funnel — no logic lives here. It ensures uv, installs the `portopt`
rem CLI from THIS checkout (the `ingestion` member provides the `portopt` dist; not
rem PyPI), sets OPTIMIZER_REPO so the out-of-repo tool venv can still locate the
rem checkout, then hands off to the tested core `portopt setup` with args.
setlocal
set "OPTIMIZER_REPO=%~dp0"

where uv >nul 2>nul || powershell -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"

rem uv drops tool executables in ~/.local/bin. astral's installer only edits the
rem registry PATH, so this session would not see a fresh uv or the portopt shim, and
rem a uv that was already installed does not imply the directory is on PATH either.
set "PATH=%USERPROFILE%\.local\bin;%PATH%"

cd /d "%~dp0"
echo Installing the portopt CLI from this checkout...
rem --force: the tool's `optimizer` executable collides with the optimizer file an older
rem setup left in ~/.local/bin, and uv will not overwrite a file it does not own.
uv tool install --reinstall --force --from ./ingestion portopt || exit /b 1

portopt setup %*
