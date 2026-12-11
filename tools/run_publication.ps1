param([Parameter(Mandatory=$true)][string]$Exe, [string]$Output = "results/publication-$((Get-Date).ToString('yyyyMMdd-HHmmss'))", [string]$Experiment = "", [switch]$Preview)
$ErrorActionPreference = 'Stop'
$cli = @('--benchmark-paper', "--benchmark-output=$Output")
if ($Preview) { $cli[0] = '--benchmark-paper-preview' }
if ($Experiment) { $cli += "--benchmark-experiment=$Experiment" }
& $Exe @cli
if ($LASTEXITCODE -ne 0) { throw "Benchmark failed: $LASTEXITCODE" }
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | Out-File "$Output/hardware.txt"
Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | Out-File "$Output/hardware.txt" -Append
Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber | Out-File "$Output/hardware.txt" -Append
python "$PSScriptRoot/analyze_pattern.py" "$Output"
if ($LASTEXITCODE -ne 0) { throw "Analysis failed: $LASTEXITCODE" }
