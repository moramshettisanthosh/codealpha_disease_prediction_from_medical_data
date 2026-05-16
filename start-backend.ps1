# Start the Disease Prediction API (port 8000)
$ProjectRoot = $PSScriptRoot
Set-Location $ProjectRoot

$python = Join-Path $ProjectRoot "venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "Creating virtual environment..."
    python -m venv venv
    & (Join-Path $ProjectRoot "venv\Scripts\pip.exe") install -r requirements.txt
}

if (-not (Test-Path "$ProjectRoot\models\heart_model.joblib")) {
    Write-Host "Training models (first run only)..."
    & $python backend\run_train.py
}

Write-Host "Starting API at http://127.0.0.1:8000"
Write-Host "API docs: http://127.0.0.1:8000/docs"
& $python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
