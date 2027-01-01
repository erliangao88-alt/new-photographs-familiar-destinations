param(
    [ValidateSet('train','verify')]
    [string]$Mode = 'train',
    [string]$Resume
)
$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$python = (Get-Command python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$logs = Join-Path $PSScriptRoot 'logs'
[IO.Directory]::CreateDirectory($logs) | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_ffffff'
$outLog = Join-Path $logs "${Mode}_$stamp.out.log"
$errLog = Join-Path $logs "${Mode}_$stamp.err.log"
$arguments = @('-B','-u','-X','utf8','-m','experiments.four_room_single.train',$Mode)
if ($Resume) {
    $checkpoint = (Resolve-Path -LiteralPath $Resume).Path
    $arguments += @('--resume', ('"' + $checkpoint + '"'))
}
$proc = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $project -WindowStyle Hidden -PassThru -RedirectStandardOutput $outLog -RedirectStandardError $errLog
if ($Mode -eq 'train') {
    [IO.File]::WriteAllText((Join-Path $logs 'latest_training_log.txt'), $outLog)
}
[pscustomobject]@{pid=$proc.Id;stdout=$outLog;stderr=$errLog} | ConvertTo-Json
