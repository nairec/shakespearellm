$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Install Visual Studio Build Tools with Desktop development with C++.' }
$visualStudio = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $visualStudio) { throw 'MSVC x64 tools not found.' }
$vcvars = Join-Path $visualStudio 'VC/Auxiliary/Build/vcvars64.bat'
$nvcc = (Get-Command nvcc.exe -ErrorAction Stop).Source
$environment = & cmd.exe /d /c ('call "' + $vcvars + '" >nul && set')
if ($LASTEXITCODE) { throw 'Could not initialize the MSVC environment.' }
foreach ($line in $environment) {
    if ($line -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
    }
}
Push-Location $root
try {
    & $nvcc -O3 --std=c++17 -arch=sm_89 --shared -o slmx_cuda.dll gpu/slmx_cuda.cu -lcublas
    if ($LASTEXITCODE) { throw 'CUDA DLL build failed.' }
} finally {
    Pop-Location
}
