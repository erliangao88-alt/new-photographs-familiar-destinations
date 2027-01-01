#requires -Version 5.1
param(
    [ValidateRange(1,10000)][int]$Tail = 1,
    [ValidateRange(1,10000)][int]$Window = 10,
    [switch]$Once,
    [string]$RunDirectory
)
$ErrorActionPreference = 'Stop'
$reader = Join-Path $PSScriptRoot 'watch.py'
$python = (Get-Command python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$viewArgs = @('-B','-u','-X','utf8',$reader,'--tail',$Tail,'--window',$Window)
if ($Once) { $viewArgs += '--once' }
if ($RunDirectory) { $viewArgs += @('--run-directory',$RunDirectory) }
$previousEncoding = [Console]::OutputEncoding
try {
    [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
    & $python @viewArgs
    if ($LASTEXITCODE -ne 0) { throw "Training log viewer exited with code $LASTEXITCODE." }
} finally {
    [Console]::OutputEncoding = $previousEncoding
}
