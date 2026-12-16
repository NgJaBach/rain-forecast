# Khởi chạy bản demo dự báo mưa trên Windows (PowerShell 5.1 hoặc 7).
#   .\chay.ps1             chỉ máy này truy cập được (http://127.0.0.1:8000/)
#   .\chay.ps1 -Lan        mở cho mọi thiết bị trong cùng mạng (host 0.0.0.0)
#   .\chay.ps1 -Offline    không gọi mạng, dùng bộ nhớ đệm và data\sample_live.json
# Nếu Windows chặn chạy script: powershell -ExecutionPolicy Bypass -File .\chay.ps1
# Lần đầu: tạo .venv, cài requirements.txt và huấn luyện models\bundle.joblib ngay trên máy này.
[CmdletBinding()]
param(
    [switch]$Lan,
    [switch]$Offline,
    [int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments, [string]$What)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Lỗi khi $What (mã thoát $LASTEXITCODE)." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

$venvPy = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPy)) {
    $sysPy = $null
    $sysArgs = @()
    if (Get-Command py -ErrorAction SilentlyContinue) { $sysPy = 'py'; $sysArgs = @('-3') }
    elseif (Get-Command python -ErrorAction SilentlyContinue) { $sysPy = 'python' }
    if (-not $sysPy) {
        Write-Host 'Không tìm thấy Python. Hãy cài Python 3.10 trở lên từ python.org (chọn "Add python.exe to PATH").' -ForegroundColor Red
        exit 1
    }
    Write-Host 'Tạo môi trường ảo .venv ...'
    Invoke-Checked $sysPy ($sysArgs + @('-m', 'venv', '.venv')) 'tạo môi trường ảo'
}

Write-Host 'Cài thư viện từ requirements.txt ...'
Invoke-Checked $venvPy @('-m', 'pip', 'install', '--disable-pip-version-check', '-q', '-r', 'requirements.txt') 'cài thư viện'

$bundle = Join-Path $PSScriptRoot 'models\bundle.joblib'
if (-not (Test-Path -LiteralPath $bundle)) {
    Write-Host 'Chưa có models\bundle.joblib: huấn luyện trên máy này (lần đầu, có thể mất vài phút) ...'
    New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot 'models') | Out-Null
    Invoke-Checked $venvPy @('train_bundle.py', '--data', 'data', '--out', 'models/bundle.joblib') 'huấn luyện gói mô hình'
}

$serverArgs = @('-m', 'raincast.server', '--bundle', 'models/bundle.joblib', '--port', "$Port")
if ($Lan) {
    $serverArgs += '--lan'
    Write-Host 'CẢNH BÁO: chế độ -Lan mở máy chủ cho mọi thiết bị trong cùng mạng.' -ForegroundColor Yellow
    Write-Host 'Windows có thể hỏi quyền tường lửa cho python.exe: chỉ cho phép với mạng riêng (Private).' -ForegroundColor Yellow
}
if ($Offline) { $serverArgs += '--offline' }

Write-Host "Địa chỉ trên máy này: http://127.0.0.1:$Port/  (Ctrl+C để dừng)" -ForegroundColor Green
& $venvPy @serverArgs
exit $LASTEXITCODE
