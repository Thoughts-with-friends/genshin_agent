# Fetch the pinned llama.cpp release (Windows CUDA binaries) and matching source tree.
# Binaries go to tools/llama.cpp/, source (convert_hf_to_gguf.py, gguf-py) to tools/llama.cpp-src/.
# Usage: powershell -ExecutionPolicy Bypass -File tools/fetch_llama_cpp.ps1 [-Cuda 12.4]
param(
    # CUDA build flavour. 12.4 runs on any driver >= 12.4; 13.5 needs a 13.5+ driver.
    [string]$Cuda = "12.4"
)
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$tag = (Get-Content (Join-Path $PSScriptRoot "LLAMA_CPP_VERSION") -Raw).Trim()
$bin = Join-Path $PSScriptRoot "llama.cpp"
$src = Join-Path $PSScriptRoot "llama.cpp-src"
$base = "https://github.com/ggml-org/llama.cpp/releases/download/$tag"

New-Item -ItemType Directory -Force -Path $bin | Out-Null
foreach ($name in @("llama-$tag-bin-win-cuda-$Cuda-x64.zip", "cudart-llama-bin-win-cuda-$Cuda-x64.zip")) {
    $zip = Join-Path $env:TEMP $name
    Write-Host "Downloading $name"
    Invoke-WebRequest -Uri "$base/$name" -OutFile $zip
    Expand-Archive -Path $zip -DestinationPath $bin -Force
    Remove-Item $zip
}

if (-not (Test-Path $src)) {
    git clone --depth 1 --branch $tag https://github.com/ggml-org/llama.cpp.git $src
}

$py = Join-Path $root ".venv/Scripts/python.exe"
uv pip install --python $py -e (Join-Path $src "gguf-py") sentencepiece protobuf
& (Join-Path $bin "llama-server.exe") --version
