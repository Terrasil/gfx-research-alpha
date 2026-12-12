[CmdletBinding()]
param(
    [string]$Exe = '',
    [string]$Out = ''
)
$ErrorActionPreference = 'Stop'
if (-not $Exe) {
    $target = 'gfx-research-alpha.exe'
    $builds = 'cmake-build-release', 'cmake-build-release/Release', 'out/build/Release', 'out/build', 'build/Release', 'build', 'cmake-build-debug'
    foreach ($dir in $builds) {
        $path = Join-Path (Join-Path $PSScriptRoot $dir) $target
        if (Test-Path -LiteralPath $path -PathType Leaf) {
            $Exe = $path
            break
        }
    }
    if (-not $Exe) {
        throw "Build $target first or supply -Exe with the path to the executable."
    }
}
$Exe = (Resolve-Path -LiteralPath $Exe).Path
if (-not $Out) { $Out = Join-Path $PSScriptRoot 'results/gallery' }
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
& $Exe '--gallery=1600' "--gallery-out=$Out"
if ($LASTEXITCODE -ne 0) { throw "Gallery export failed with exit code $LASTEXITCODE." }
