# О29: запуск llama-server ОТСОЕДИНЁННО от чата (Start-Process, скрытое окно).
# PID пишется в train2/distill/pids.json.
# Запуск:  powershell.exe -NoProfile -ExecutionPolicy Bypass -File start_server.ps1
$ErrorActionPreference = "Stop"

$base   = "C:/Users/mixai/Desktop/llm-from-scratch/train2/distill"
$exe    = "C:/Users/mixai/Desktop/osa_materials/llama.cpp/b13132-vulkan/llama-server.exe"
$model  = "C:/Users/mixai/Desktop/osa_materials/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
$log    = "$base/llama_server_20261210.log"

$env:GGML_VK_VISIBLE_DEVICES = "0"

$args = @(
    "-m", "`"$model`"",
    "-ngl", "99",
    "-ncmoe", "99",
    "-t", "6",
    "-c", "4096",
    "--port", "8081",
    "--host", "127.0.0.1"
)

$p = Start-Process -FilePath $exe -ArgumentList $args `
        -WorkingDirectory "C:/Users/mixai/Desktop/osa_materials" `
        -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"

$obj = [ordered]@{
    llama_server_pid = $p.Id
    started          = (Get-Date).ToString("s")
    exe              = $exe
    model            = $model
    log              = $log
    log_err          = "$log.err"
    port             = 8081
    args             = ($args -join " ")
}
$json = $obj | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText("$base/pids.json", $json, [System.Text.Encoding]::UTF8)

Write-Output "llama-server PID = $($p.Id)"
Write-Output "pids.json -> $base/pids.json"
Write-Output "log       -> $log"
