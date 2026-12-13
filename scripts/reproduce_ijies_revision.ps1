# Re-runs every experiment added for the IJIES revision. No API key or network is needed.
#
#   powershell -ExecutionPolicy Bypass -File scripts\reproduce_ijies_revision.ps1 [-Cpu 2] [-OutputDir results\_scratch\ijies_revision]
#
# Timing steps: close other programs and plug the laptop in first. -Cpu pins the process to one
# logical CPU; on a CPU with fast and slow cores choose a fast one (logical CPUs 0-3 on an i5-1235U).
param(
    [int]$Cpu = 2,
    [string]$OutputDir = "results\_scratch\ijies_revision",  # the published files in results\ijies_revision stay untouched
    [switch]$TimingOnly
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"

$steps = @(
    @("benchmark.microbenchmarks", "--cpu", "$Cpu"),
    @("benchmark.policy_comparison", "--cpu", "$Cpu"),
    @("benchmark.deployment_comparison", "--cpu", "$Cpu")
)
if (-not $TimingOnly) {
    $steps += , @("benchmark.concurrency_eval")
    $steps += , @("benchmark.session_ablation")
    $steps += , @("benchmark.attempt_accounting", "--input-dir", "results\paper_eval_v2")
    $steps += , @("benchmark.fuzzer")
    $steps += , @("benchmark.ast_mutator")
}
foreach ($step in $steps) {
    Write-Output ("[{0:HH:mm:ss}] {1}" -f (Get-Date), ($step -join " "))
    & $python -m @step --output-dir $OutputDir
    if ($LASTEXITCODE -ne 0) { throw "$($step[0]) failed with exit code $LASTEXITCODE" }
}
if (-not $TimingOnly) {
    # The same mutants scored with earlier, smaller test suites.
    $survivors = "tests/unit/test_engine_survivors.py"
    $handlerSurvivors = "tests/unit/test_handler_survivors.py"
    $suites = @{
        "mutation_before_revision_tests" = @(
            "${survivors}::test_kill_mut_engine_029_early_exit_waits_for_the_most_specific_deny",
            "${survivors}::test_kill_early_exit_mutants_a_decided_deny_survives_a_later_rule_that_fails",
            "${handlerSurvivors}::test_kill_mut_036_conflicting_aliases_are_rejected_whatever_they_name"
        )
        "mutation_without_survivor_tests" = @(
            $survivors, "tests/unit/test_rules_survivors.py", $handlerSurvivors
        )
    }
    foreach ($name in $suites.Keys) {
        Write-Output ("[{0:HH:mm:ss}] benchmark.ast_mutator ({1})" -f (Get-Date), $name)
        & $python -m benchmark.ast_mutator --output-dir (Join-Path $OutputDir $name) --leave-out @($suites[$name])
        if ($LASTEXITCODE -ne 0) { throw "$name failed with exit code $LASTEXITCODE" }
    }
}
Write-Output ("[{0:HH:mm:ss}] finished" -f (Get-Date))
