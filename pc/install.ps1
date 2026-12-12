# Installs the run queue on a Windows PC with WSL: copies setup.sh and this script to %USERPROFILE%\spider and registers
# the spider-pueue task, which runs pc/daemon.sh (the pueue daemon) in WSL's Ubuntu-22.04, logged on or not, and again
# at every startup; runs are queued with pc/submit.sh from the Mac. The daemon must be started through the task: since
# WSL 3, a process started over ssh dies when the ssh session ends. Run setup.sh first (it installs pueue).
# It also writes %USERPROFILE%\.wslconfig with WSL's idle shutdowns off: by default WSL stops a distribution 15 s and
# its VM 60 s after the last wsl.exe session ends, killing every process started without one.
# The tasks of the old runner (spider-evolve, spider-evolve-2: args.txt) are removed.
$dir = "$env:USERPROFILE\spider"
New-Item -ItemType Directory -Force $dir | Out-Null
if ($PSScriptRoot -ne $dir) {
  Copy-Item "$PSScriptRoot\setup.sh", "$PSScriptRoot\install.ps1" $dir -Force
}
$config = "$env:USERPROFILE\.wslconfig"
if (-not (Test-Path $config)) {
  Set-Content $config "[general]`r`ninstanceIdleTimeout=-1`r`n`r`n[wsl2]`r`nvmIdleTimeout=-1"
  "Wrote $config; wsl --shutdown applies it (stopping every run)"
} elseif (-not (Select-String -Path $config -Pattern "vmIdleTimeout=-1" -Quiet)) {
  "Warning: $config exists; add instanceIdleTimeout=-1 under [general] and vmIdleTimeout=-1 under [wsl2]"
}
foreach ($old in "spider-evolve", "spider-evolve-2") {
  if (Get-ScheduledTask -TaskName $old -ErrorAction SilentlyContinue) { Unregister-ScheduledTask -TaskName $old -Confirm:$false }
}
$p = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType S4U -RunLevel Highest
$s = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
$t = New-ScheduledTaskTrigger -AtStartup
$a = New-ScheduledTaskAction -Execute "wsl.exe" -Argument "-d Ubuntu-22.04 --cd ~ -- setsid -w bash evolved-spiderpi-pro-hexapod-brain/pc/daemon.sh"
Register-ScheduledTask -TaskName "spider-pueue" -Action $a -Trigger $t -Principal $p -Settings $s -Force | Out-Null
Start-ScheduledTask -TaskName "spider-pueue"
"Installed: the spider-pueue task runs pc/daemon.sh; set the slots with pueue parallel N"
