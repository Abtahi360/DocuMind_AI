# Packages the project source (no PDF, no .env, no artifacts/outputs) into a zip with forward-slash paths.
param([string]$OutZip = (Join-Path $env:TEMP 'documind_source.zip'))
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$root = Split-Path $PSScriptRoot -Parent
$include = @('app', 'ingest', 'eval\questions', 'eval\__init__.py', 'eval\run_eval.py', 'tests', 'data\curated', 'requirements.txt', '.env.example', 'README.md')
if (Test-Path $OutZip) { Remove-Item $OutZip -Force }
$zip = [System.IO.Compression.ZipFile]::Open($OutZip, 'Create')
$count = 0
try {
    foreach ($rel in $include) {
        $path = Join-Path $root $rel
        if (-not (Test-Path $path)) { continue }
        $files = if ((Get-Item $path).PSIsContainer) { Get-ChildItem $path -Recurse -File } else { @(Get-Item $path) }
        foreach ($f in $files) {
            if ($f.FullName -match '__pycache__|\.pyc$|\.pdf$|\\\.env$') { continue }
            $entry = $f.FullName.Substring($root.Length + 1).Replace('\', '/')
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $f.FullName, $entry) | Out-Null
            $count++
        }
    }
} finally { $zip.Dispose() }
Write-Output "$count files -> $OutZip"
