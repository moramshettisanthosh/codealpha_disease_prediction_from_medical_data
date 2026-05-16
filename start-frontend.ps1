# Start the React frontend (port 5173)
$ProjectRoot = $PSScriptRoot
Set-Location (Join-Path $ProjectRoot "frontend")

if (-not (Test-Path "node_modules")) {
    Write-Host "Installing npm packages..."
    npm install
}

Write-Host "Starting UI at http://localhost:5173"
npm run dev
