<#
.SYNOPSIS
  Build the Rust GPU engine and assemble the Multi-Paint GPU Blender extension.

.DESCRIPTION
  1. cargo build --release in multi_paint_gpu/ (needs the Rust toolchain:
     winget install Rustlang.Rustup, plus Visual Studio Build Tools).
  2. Copies the resulting multi_paint_gpu.dll into multi_paint_gpu_addon/ as
     multi_paint_gpu.pyd (Python extension module, abi3 -> works for Blender 4.2+).
  3. Optionally packages the add-on with Blender's extension builder and/or
     installs it into the given Blender.

.EXAMPLE
  .\build_gpu_addon.ps1
  .\build_gpu_addon.ps1 -Blender "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -Package -Install
#>
param(
    [string]$Blender = "",
    [switch]$Package,
    [switch]$Install,
    [switch]$Test
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$crate = Join-Path $root "multi_paint_gpu"
$addon = Join-Path $root "multi_paint_gpu_addon"

$cargo = Get-Command cargo -ErrorAction SilentlyContinue
if (-not $cargo) {
    $candidate = Join-Path $env:USERPROFILE ".cargo\bin\cargo.exe"
    if (Test-Path $candidate) { $env:PATH = "$(Split-Path $candidate);$env:PATH" }
    else { throw "cargo not found. Install Rust: winget install Rustlang.Rustup" }
}

Push-Location $crate
try {
    if ($Test) {
        Write-Host "== cargo test (pure Rust engine, needs a GPU) ==" -ForegroundColor Cyan
        cargo test --no-default-features -- --test-threads=1
        if ($LASTEXITCODE -ne 0) { throw "cargo test failed" }
    }
    Write-Host "== cargo build --release ==" -ForegroundColor Cyan
    cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
}
finally { Pop-Location }

$dll = Join-Path $crate "target\release\multi_paint_gpu.dll"
$pyd = Join-Path $addon "multi_paint_gpu.pyd"
Copy-Item $dll $pyd -Force
Write-Host "Copied engine to $pyd" -ForegroundColor Green

if ($Package -or $Install) {
    if (-not $Blender) {
        $found = Get-ChildItem "C:\Program Files\Blender Foundation\Blender *\blender.exe" -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending | Select-Object -First 1
        if (-not $found) { throw "Blender not found; pass -Blender <path to blender.exe>" }
        $Blender = $found.FullName
    }
    $out = Join-Path $root "dist"
    New-Item -ItemType Directory -Path $out -Force | Out-Null
    Write-Host "== blender --command extension build ==" -ForegroundColor Cyan
    & $Blender --command extension build --source-dir $addon --output-dir $out
    if ($LASTEXITCODE -ne 0) { throw "extension build failed" }
    $zip = Get-ChildItem (Join-Path $out "multi_paint_gpu-*.zip") | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    Write-Host "Package: $($zip.FullName)" -ForegroundColor Green
    if ($Install) {
        Write-Host "== blender --command extension install-file ==" -ForegroundColor Cyan
        & $Blender --command extension install-file --repo user_default --enable $zip.FullName
        if ($LASTEXITCODE -ne 0) { throw "extension install failed" }
    }
}
