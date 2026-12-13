[CmdletBinding()]
param(
    [ValidateRange(320,7680)][int]$Width = 3840,
    [string]$Exe = '',
    [string]$Out = ''
)
$ErrorActionPreference = 'Stop'
if ($Width % 16 -ne 0) { throw 'Width must be a multiple of 16.' }
$Height = [int]($Width * 9 / 16)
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
& $Exe "--gallery=$Width" "--gallery-out=$Out"
if ($LASTEXITCODE -ne 0) { throw "Gallery export failed with exit code $LASTEXITCODE." }
