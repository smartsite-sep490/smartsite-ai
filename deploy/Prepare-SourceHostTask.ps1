# Prepare a disabled definition offline. Never register, enable or start a task.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OperatorProfile,
    [Parameter(Mandatory)][string]$Interpreter,
    [Parameter(Mandatory)][ValidatePattern('^S-1-5-21-\d+-\d+-\d+-\d+$')][string]$OperatorSid,
    [Parameter(Mandatory)][string]$OutputFile
)
$ErrorActionPreference = 'Stop'
$sid = [Security.Principal.SecurityIdentifier]::new($OperatorSid)
try { $null = $sid.Translate([Security.Principal.NTAccount]) }
catch { throw 'Operator SID cannot be resolved on this host.' }
foreach ($path in @($OperatorProfile, $Interpreter, $OutputFile)) {
    if ($path -notmatch '^[a-zA-Z]:\\' -or $path.Contains('%') -or $path.Contains('$(')) {
        throw 'Use absolute local paths without task substitution variables.'
    }
}
if ([IO.Path]::GetFileName($Interpreter) -ne 'python.exe') { throw 'Expected installed python.exe' }
$check = @"
import sys
from pathlib import Path
from smartsite_ai.tools.source_host_task import scheduled_guard
from smartsite_ai.tools.source_operator import load_operator_profile
from smartsite_ai.tools.operator_watchdog import maintenance_requested
state = load_operator_profile(Path(sys.argv[1])).state_directory
if maintenance_requested(state):
    sys.exit(1)
for name in ('scheduled-halted', 'scheduled-attempt-0', 'scheduled-attempt-1', 'scheduled-attempt-2'):
    try:
        (state / name).lstat()
    except FileNotFoundError:
        continue
    sys.exit(1)
print(str(state).encode('utf-8').hex())
"@
$encoded = & $Interpreter -I -c $check $OperatorProfile 2>$null
if ($LASTEXITCODE -ne 0 -or @($encoded).Count -ne 1 -or $encoded -notmatch '^(?:[a-f0-9]{2})+$') {
    throw 'Check isolated Python installation, profile, maintenance and existing retry state.'
}
$state = [Text.Encoding]::UTF8.GetString([byte[]]@(for ($i=0; $i -lt $encoded.Length; $i+=2) {
    [Convert]::ToByte($encoded.Substring($i,2),16)
}))
if ($state.Contains('%') -or $state.Contains('$(') -or $state.EndsWith('\')) { throw 'Invalid state path' }
[xml]$xml = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'source-host-task.example.xml') -Raw
$xml.Task.Principals.Principal.UserId = $sid.Value
$exec = $xml.Task.Actions.Exec
$exec.Command = $Interpreter
$exec.WorkingDirectory = [IO.Path]::GetDirectoryName($OperatorProfile)
$exec.Arguments = '-I -m smartsite_ai.tools.source_host_task --retry-directory "{0}" --profile "{1}" --retry-spawn-memory --stall-timeout-seconds 120' -f $state,$OperatorProfile
$service = New-Object -ComObject Schedule.Service
$service.Connect()
$definition = $service.NewTask(0)
$definition.XmlText = $xml.OuterXml
if ($definition.Settings.Enabled -or $definition.Principal.RunLevel -ne 0 -or
    $definition.Principal.LogonType -ne 1 -or $definition.Triggers.Count -ne 4 -or
    $definition.Settings.MultipleInstances -ne 2 -or $definition.Actions.Count -ne 1) {
    throw 'Unexpected boot task policy.'
}
for ($i=1; $i -le 4; $i++) {
    $trigger = $definition.Triggers.Item($i)
    if ($trigger.Type -ne 8 -or [Xml.XmlConvert]::ToTimeSpan($trigger.Delay).TotalSeconds -ne (45+15*$i) -or
        [Xml.XmlConvert]::ToTimeSpan($trigger.Repetition.Interval).TotalSeconds -ne 60) {
        throw 'Unexpected boot trigger cadence.'
    }
}
# TASK_VALIDATE_ONLY is exclusive with create/update. Never pass credentials.
$validateOnly = 0x1
$null = $service.GetFolder('\').RegisterTask(
    'SmartSite-M2-ValidateOnly', $xml.OuterXml, $validateOnly, $null, $null, 0, $null)
$file = [IO.File]::Open($OutputFile,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
try { $xml.Save($file) } finally { $file.Dispose() }
Write-Output 'Disabled definition prepared. No task registered.'
