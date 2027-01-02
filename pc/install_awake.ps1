# Lets a Windows PC sleep when it has no work, run as an administrator (ssh from the Mac is one):
#
#     powershell -ExecutionPolicy Bypass -File install_awake.ps1 [-Minutes 30]
#
# Copies pc/awake.ps1 to %USERPROFILE%\spider and registers the spider-awake task, which runs it every minute, logged on
# or not, as this user (pueue lives in this user's WSL). Sets the power plan to sleep after MINUTES with no input (with
# awake.ps1 resetting the timer while there is work), never to hibernate (Wake-on-LAN does not wake it from there), and
# not to fall back asleep 2 minutes after a wake with nobody at the PC (a wake by Wake-on-LAN, pc/wake.sh, is one). The
# wired network adapters wake it on a magic packet only, not on any packet addressed to it.
param([int]$Minutes = 30)
$dir = "$env:USERPROFILE\spider"
New-Item -ItemType Directory -Force $dir | Out-Null
if ($PSScriptRoot -ne $dir) { Copy-Item "$PSScriptRoot\awake.ps1", "$PSScriptRoot\install_awake.ps1" $dir -Force }
powercfg /change standby-timeout-ac $Minutes
powercfg /change hibernate-timeout-ac 0
powercfg /setacvalueindex SCHEME_CURRENT SUB_SLEEP UNATTENDSLEEP 0
powercfg /setactive SCHEME_CURRENT
$p = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType S4U -RunLevel Highest
$s = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
$t = New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 1)
$a = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$dir\awake.ps1`""
Register-ScheduledTask -TaskName "spider-awake" -Action $a -Trigger $t -Principal $p -Settings $s -Force | Out-Null
foreach ($nic in Get-NetAdapter -Physical | Where-Object { $_.MediaType -eq "802.3" }) {
  $pm = Get-NetAdapterPowerManagement -Name $nic.Name
  if ($pm.WakeOnMagicPacket -ne "Enabled" -or $pm.WakeOnPattern -ne "Disabled") {
    # Restarts the adapter: an ssh session running this drops (ssh -o ServerAliveInterval=5 notices)
    Set-NetAdapterPowerManagement -Name $nic.Name -WakeOnMagicPacket Enabled -WakeOnPattern Disabled
  }
  "$($nic.InterfaceDescription): wakes on a magic packet to $($nic.MacAddress)"
}
"Installed: sleeps after $Minutes min with no input and no work (pc/awake.ps1; log in $dir\awake.log)"
