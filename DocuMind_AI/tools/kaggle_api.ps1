# Kaggle REST helpers for Windows PowerShell 5.1 (no Python / kaggle CLI needed).
# Usage: . .\tools\kaggle_api.ps1 ; Set-KaggleAccount brave ; ...
# The API key is read from C:\Users\<you>\.kaggle\<account>\kaggle.json and only sent to kaggle.com.

$ErrorActionPreference = 'Stop'
$script:KaggleBase = 'https://www.kaggle.com/api/v1'
$script:KaggleHeaders = $null
$script:KaggleUser = $null

function Set-KaggleAccount([string]$Account = 'brave') {
    $path = Join-Path $env:USERPROFILE ".kaggle\$Account\kaggle.json"
    $cfg = Get-Content $path -Raw | ConvertFrom-Json
    $script:KaggleUser = $cfg.username
    $pair = [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes("$($cfg.username):$($cfg.key)"))
    $script:KaggleHeaders = @{ Authorization = "Basic $pair" }
    return $cfg.username
}

function Invoke-Kaggle([string]$Method, [string]$Path, $Body = $null) {
    $uri = "$script:KaggleBase/$Path"
    $params = @{ Method = $Method; Uri = $uri; Headers = $script:KaggleHeaders; UseBasicParsing = $true }
    if ($null -ne $Body) {
        $json = $Body | ConvertTo-Json -Depth 20 -Compress
        $params.Body = [Text.Encoding]::UTF8.GetBytes($json)
        $params.ContentType = 'application/json; charset=utf-8'
    }
    try {
        return Invoke-RestMethod @params
    } catch {
        $resp = $_.Exception.Response
        $detail = ''
        if ($resp) {
            $reader = New-Object IO.StreamReader($resp.GetResponseStream())
            $detail = $reader.ReadToEnd()
        }
        throw "Kaggle $Method $Path failed: $($_.Exception.Message) $detail"
    }
}

function Send-KaggleBlob([string]$FilePath) {
    $item = Get-Item $FilePath
    $epoch = [int][double]::Parse((Get-Date $item.LastWriteTimeUtc -UFormat %s))
    $start = Invoke-Kaggle POST 'blobs/upload' @{ type = 'dataset'; name = $item.Name; contentLength = $item.Length; lastModifiedEpochSeconds = $epoch }
    $bytes = [IO.File]::ReadAllBytes($item.FullName)
    Invoke-WebRequest -Method Put -Uri $start.createUrl -Body $bytes -ContentType 'application/octet-stream' -UseBasicParsing | Out-Null
    return $start.token
}

function New-KaggleDataset([string]$Slug, [string]$Title, [string[]]$Files) {
    $tokens = @($Files | ForEach-Object { @{ token = (Send-KaggleBlob $_) } })
    $body = @{ ownerSlug = $script:KaggleUser; slug = $Slug; title = $Title; licenseName = 'unknown'; isPrivate = $true;
               convertToCsv = $false; categoryIds = @(); files = $tokens }
    return Invoke-Kaggle POST 'datasets/create/new' $body
}

function New-KaggleDatasetVersion([string]$Slug, [string]$Notes, [string[]]$Files) {
    $tokens = @($Files | ForEach-Object { @{ token = (Send-KaggleBlob $_) } })
    $body = @{ versionNotes = $Notes; deleteOldVersions = $false; convertToCsv = $false; categoryIds = @(); files = $tokens }
    return Invoke-Kaggle POST "datasets/create/version/$script:KaggleUser/$Slug" $body
}

function Get-KaggleDatasetStatus([string]$Slug) {
    return Invoke-Kaggle GET "datasets/status/$script:KaggleUser/$Slug"
}

function Push-KaggleNotebook([string]$Slug, [string]$Title, [string]$NotebookPath, [string[]]$Datasets) {
    $text = [IO.File]::ReadAllText($NotebookPath, [Text.Encoding]::UTF8)
    $body = @{ slug = "$script:KaggleUser/$Slug"; newTitle = $Title; text = $text; language = 'python'; kernelType = 'notebook';
               isPrivate = $true; enableGpu = $false; enableTpu = $false; enableInternet = $true;
               datasetDataSources = @($Datasets); competitionDataSources = @(); kernelDataSources = @(); modelDataSources = @(); categoryIds = @() }
    return Invoke-Kaggle POST 'kernels/push' $body
}

function Get-KaggleKernelStatus([string]$Slug) {
    return Invoke-Kaggle GET "kernels/status?userName=$script:KaggleUser&kernelSlug=$Slug"
}

function Save-KaggleKernelOutput([string]$Slug, [string]$OutDir) {
    New-Item -ItemType Directory -Force $OutDir | Out-Null
    $out = Invoke-Kaggle GET "kernels/output?userName=$script:KaggleUser&kernelSlug=$Slug"
    if ($out.log) { [IO.File]::WriteAllText((Join-Path $OutDir 'kernel.log'), [string]$out.log, [Text.Encoding]::UTF8) }
    foreach ($f in $out.files) {
        $target = Join-Path $OutDir ($f.fileName -replace '/', '\')
        New-Item -ItemType Directory -Force (Split-Path $target) | Out-Null
        Invoke-WebRequest -Uri $f.url -OutFile $target -UseBasicParsing
    }
    return @($out.files).Count
}

function Save-KaggleNotebook([string]$Slug, [string]$OutPath) {
    $pull = Invoke-Kaggle GET "kernels/pull?userName=$script:KaggleUser&kernelSlug=$Slug"
    [IO.File]::WriteAllText($OutPath, [string]$pull.blob.source, [Text.Encoding]::UTF8)
    return $pull.metadata
}
