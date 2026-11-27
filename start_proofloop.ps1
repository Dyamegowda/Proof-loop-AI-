# PowerShell One-Click Launcher for PROOFLOOP AI (Backend + Frontend)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=========================================================" -ForegroundColor Cyan
Write-Host "  PROOFLOOP AI - Autonomous Hypothesis Falsification Lab " -ForegroundColor Cyan
Write-Host "=========================================================" -ForegroundColor Cyan

$pythonExe = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    Write-Error "Virtual environment not found at $pythonExe. Run 'python -m venv .venv' first."
}

$npmExe = (Get-Command npm.cmd -ErrorAction SilentlyContinue).Source
if (-not $npmExe) { $npmExe = "npm.cmd" }

Write-Host "[1/2] Starting FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
$backendJob = Start-Process -FilePath $pythonExe -ArgumentList "-m uvicorn backend.server:app --host 127.0.0.1 --port 8000" -WorkingDirectory $PSScriptRoot -PassThru -WindowStyle Normal

Write-Host "[2/2] Starting React Frontend on http://localhost:5173 ..." -ForegroundColor Green
$frontendJob = Start-Process -FilePath $npmExe -ArgumentList "--prefix frontend run dev" -WorkingDirectory $PSScriptRoot -PassThru -WindowStyle Normal

Write-Host "`nPROOFLOOP AI is running!" -ForegroundColor Yellow
Write-Host "  -> Research Dashboard: http://localhost:5173"
Write-Host "  -> FastAPI Swagger Docs: http://127.0.0.1:8000/docs"
Write-Host "`nPress Enter to shut down both servers..."
Read-Host

Stop-Process -Id $backendJob.Id -ErrorAction SilentlyContinue
Stop-Process -Id $frontendJob.Id -ErrorAction SilentlyContinue
Write-Host "Servers stopped." -ForegroundColor Cyan
