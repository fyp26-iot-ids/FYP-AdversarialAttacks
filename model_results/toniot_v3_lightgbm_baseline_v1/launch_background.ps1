param([switch]$StartTraining, [ValidateSet('Pilot','Run')][string]$Mode='Pilot', [ValidateRange(1,5)][int]$Fold=1)
$ErrorActionPreference='Stop'
if (-not $StartTraining) { throw 'No training launched. Explicit authorization and -StartTraining are required.' }
$experiment=$PSScriptRoot
$project=Split-Path (Split-Path $experiment -Parent) -Parent
$python=Join-Path $project '.venv\Scripts\python.exe'
if (-not(Test-Path -LiteralPath $python)) { throw 'Create the approved .venv in the project root first.' }
$id=[Guid]::NewGuid().ToString('N')
$launch=Join-Path $experiment "launches\$id"
New-Item -ItemType Directory -Path $launch | Out-Null
$arguments=@('-u','-B',([char]34 + (Join-Path $experiment 'runner.py') + [char]34),'--run-id',$id)
if ($Mode -eq 'Pilot') { $arguments+=@('--pilot',"$Fold") } else { $arguments+='--run' }
$process=Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $project -WindowStyle Hidden -RedirectStandardOutput (Join-Path $launch 'stdout.log') -RedirectStandardError (Join-Path $launch 'stderr.log') -PassThru
$process.Id | Set-Content -LiteralPath (Join-Path $launch 'supervisor.pid')
$deadline=(Get-Date).AddSeconds(15)
do {
    Start-Sleep -Milliseconds 200
    $process.Refresh()
    if ($process.HasExited) { $process.WaitForExit(); throw "Supervisor exited during launch. Inspect $launch\stderr.log and status.json." }
    $statusPath=Join-Path $experiment 'status.json'
    if (Test-Path -LiteralPath $statusPath) {
        $state=Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
        if ($state.run_id -eq $id) { Write-Output "Supervisor accepted $Mode; state=$($state.state). Monitor $statusPath. Logs: $launch"; exit 0 }
    }
} while ((Get-Date) -lt $deadline)
throw "No startup acknowledgment within 15 seconds. Process may still be alive (PID $($process.Id)); inspect $launch before retrying."
