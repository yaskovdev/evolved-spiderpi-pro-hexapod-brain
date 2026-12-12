# Installs the runner on a Windows PC with WSL: copies this folder's scripts to %USERPROFILE%\spider (keeping its
# args.txt) and registers the spider-evolve task, which runs run.sh in WSL's Ubuntu-22.04, logged on or not, and
# again at every startup; and spider-evolve-2, the same with args2.txt. Runs should be started through these tasks:
# since WSL 3, a run started over ssh dies when the ssh session ends. It also writes %USERPROFILE%\.wslconfig with
# WSL's idle shutdowns off: by default WSL stops a distribution 15 s and its VM 60 s after the last wsl.exe session
# ends, killing every run started without one (nohup over ssh) once the tasks' runs finish.
$dir = "$env:USERPROFILE\spider"
New-Item -ItemType Directory -Force $dir | Out-Null
if ($PSScriptRoot -ne $dir) {
  Copy-Item "$PSScriptRoot\run.sh", "$PSScriptRoot\setup.sh", "$PSScriptRoot\status.sh", "$PSScriptRoot\start.cmd", "$PSScriptRoot\stop.cmd", "$PSScriptRoot\install.ps1" $dir -Force
}
foreach ($f in "args.txt", "args2.txt") {
  if (-not (Test-Path "$dir\$f")) { Set-Content "$dir\$f" "# one run per line, e.g. spider.planner2d evolve ... --run runs/<name>" }
}
$config = "$env:USERPROFILE\.wslconfig"
if (-not (Test-Path $config)) {
  Set-Content $config "[general]`r`ninstanceIdleTimeout=-1`r`n`r`n[wsl2]`r`nvmIdleTimeout=-1"
  "Wrote $config; wsl --shutdown applies it (stopping every run)"
} elseif (-not (Select-String -Path $config -Pattern "vmIdleTimeout=-1" -Quiet)) {
  "Warning: $config exists; add instanceIdleTimeout=-1 under [general] and vmIdleTimeout=-1 under [wsl2]"
}
$linux = "/mnt/" + $dir.Substring(0, 1).ToLower() + $dir.Substring(2).Replace("\", "/")
$p = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType S4U -RunLevel Highest
$s = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
$t = New-ScheduledTaskTrigger -AtStartup
foreach ($n in @(@("spider-evolve", ""), @("spider-evolve-2", " args2.txt"))) {
  $a = New-ScheduledTaskAction -Execute "wsl.exe" -Argument "-d Ubuntu-22.04 -- setsid -w bash $linux/run.sh$($n[1])"
  Register-ScheduledTask -TaskName $n[0] -Action $a -Trigger $t -Principal $p -Settings $s -Force | Out-Null
}
"Installed in $dir; the task runs $linux/run.sh"
