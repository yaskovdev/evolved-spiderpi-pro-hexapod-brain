# Run every minute by the spider-awake task (pc/install_awake.ps1): keeps the PC awake while it has work, so that
# Windows' own sleep timeout (no input for that long, no app asking to stay awake: a video, a remote desktop) puts it to
# sleep only when the queue is empty and nobody uses it. ssh from the Mac wakes it (pc/wake.sh). Work is:
# - a task in pueue that is not done (queued, running, paused, or stashed to start at a time),
# - an ssh session open for 2 minutes or more (a quick command does not count, a shell left open does),
# - 2 or more cores busy, or the GPU drawing over 60 W (work run outside pueue),
# - the file %USERPROFILE%\spider\awake.hold (New-Item it to keep the PC awake by hand, Remove-Item to let it sleep).
# If pueue does not answer, that counts as work too. Each minute it finds work it resets the sleep timer
# (SetThreadExecutionState), and it logs why to %USERPROFILE%\spider\awake.log.
$dir = "$env:USERPROFILE\spider"
$log = "$dir\awake.log"

function Get-Work {
  if (Test-Path "$dir\awake.hold") { return "awake.hold" }
  $job = Start-Job { wsl.exe -d Ubuntu-22.04 --cd ~ -- .local/bin/pueue status --json }
  if (Wait-Job $job -Timeout 60) { $json = Receive-Job $job -ErrorAction SilentlyContinue | Out-String }
  Remove-Job $job -Force
  try { $tasks = ($json | ConvertFrom-Json).tasks } catch { return "pueue did not answer" }
  foreach ($task in $tasks.PSObject.Properties.Value) {
    $status = $task.status
    $state = if ($status -is [string]) { $status } else { $status.PSObject.Properties.Name | Select-Object -First 1 }
    if ($state -in "Queued", "Running", "Paused", "Locked") { return "pueue task $($task.id) $state" }
    if ($state -eq "Stashed" -and $status.Stashed.enqueue_at) { return "pueue task $($task.id) stashed till $($status.Stashed.enqueue_at)" }
  }
  $listener = (Get-CimInstance Win32_Service -Filter "Name='sshd'").ProcessId
  $old = (Get-Date).AddMinutes(-2)
  $ssh = @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$listener" | Where-Object { $_.CreationDate -lt $old })
  if ($ssh.Count) { return "$($ssh.Count) ssh session(s)" }
  $cpu = (Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 5 -MaxSamples 1).CounterSamples[0].CookedValue
  $cores = $cpu * [Environment]::ProcessorCount / 100
  if ($cores -ge 2) { return "{0:N1} cores busy" -f $cores }
  $smi = "$env:SystemRoot\System32\nvidia-smi.exe"
  if (Test-Path $smi) {
    $watts = [double](& $smi --query-gpu=power.draw --format=csv,noheader,nounits | Select-Object -First 1)
    if ($watts -gt 60) { return "GPU at $watts W" }
  }
  return $null
}

$work = Get-Work
if ($work) {
  Add-Type -Namespace Spider -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
  [Spider.Power]::SetThreadExecutionState(1) | Out-Null  # ES_SYSTEM_REQUIRED: resets the sleep timer
}
$line = "{0:yyyy-MM-dd HH:mm} {1}" -f (Get-Date), ($(if ($work) { "awake: $work" } else { "idle" }))
$lines = @(Get-Content $log -Tail 2999 -ErrorAction SilentlyContinue) + $line
Set-Content $log $lines
