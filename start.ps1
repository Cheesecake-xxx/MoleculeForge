$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (!(Test-Path '.venv/Scripts/python.exe')) { throw 'Run setup.ps1 first.' }
if (!(Test-Path 'frontend/dist/index.html')) { throw 'Build frontend first: cd frontend; npm.cmd run build' }
Write-Host 'MoleculeForge: http://127.0.0.1:8000 (Ctrl+C to stop)'
& ./.venv/Scripts/python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
