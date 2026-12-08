
$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$Python = ".\.venv\Scripts\python.exe"

if (!(Test-Path $Python)) {
    throw "Python virtual environment not found."
}

if (!(Test-Path "frontend\dist\index.html")) {
    throw "Build the frontend using npm run build first."
}

if (!(Test-Path "artifacts\retrieval\chunks.jsonl")) {
    throw "Retrieval index not found."
}

Write-Host ""
Write-Host "================================"
Write-Host "          S O P H O S"
Write-Host "================================"
Write-Host ""
Write-Host "Open http://127.0.0.1:8000/app"
Write-Host ""

& $Python -m uvicorn src.api.main:app `
    --host 127.0.0.1 `
    --port 8000
