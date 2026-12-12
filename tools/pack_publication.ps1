param([Parameter(Mandatory=$true)][string]$Run, [string]$Output="publication-supplement.zip")
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $Run).Path
if (-not (Test-Path -LiteralPath (Join-Path $root 'status.txt'))) {throw 'Missing status.txt'}
if (-not (Select-String -LiteralPath (Join-Path $root 'status.txt') -Pattern '^complete=1$' -Quiet)) {throw 'Run incomplete'}
$temp=Join-Path ([System.IO.Path]::GetTempPath()) ('alpha-paper-'+[guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path (Join-Path $temp 'captures') -Force | Out-Null
try {
    Get-ChildItem -LiteralPath $root -File | Where-Object {$_.Extension -in '.csv','.txt','.json'} | Copy-Item -Destination $temp
    Get-ChildItem -LiteralPath (Join-Path $root 'captures') -File | Where-Object {$_.Extension -eq '.png' -or $_.Name -match '-(overdraw|ssao)\.pfm$'} | Copy-Item -Destination (Join-Path $temp 'captures')
    Compress-Archive -Path (Join-Path $temp '*') -DestinationPath $Output -Force
} finally {Remove-Item -LiteralPath $temp -Recurse -Force}
