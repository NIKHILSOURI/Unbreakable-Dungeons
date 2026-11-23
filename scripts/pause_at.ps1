# Pause all experiment work at the given local time: stop the run_*.sh chains and every python.exe except the
# local viewer web server (http.server). Keeps enforcing for 30 minutes so nothing queued restarts.
param([string]$At = "2026-11-23 08:30")
$t = [datetime]::ParseExact($At, "yyyy-MM-dd HH:mm", $null)
while ((Get-Date) -lt $t) { Start-Sleep -Seconds 20 }
$root = Split-Path -Parent $PSScriptRoot
New-Item -ItemType File -Force -Path (Join-Path $root "results\PAUSED_0830") | Out-Null
$end = (Get-Date).AddMinutes(30)
while ((Get-Date) -lt $end) {
  Get-CimInstance Win32_Process -Filter "Name='bash.exe'" | Where-Object { $_.CommandLine -match 'run_[a-z0-9]+\.sh' } | ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop } catch {} }
  Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -notmatch 'http\.server' } | ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop } catch {} }
  Start-Sleep -Seconds 10
}
"paused at $(Get-Date)" | Out-File -Encoding utf8 (Join-Path $root "results\PAUSED_0830")
