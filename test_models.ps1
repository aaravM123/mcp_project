# PowerShell script to test model callers
# Usage: .\test_models.ps1

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "Testing Model Caller Classes" -ForegroundColor Cyan
Write-Host "========================================`n" -ForegroundColor Cyan

Write-Host "Note: API keys are loaded from .env.local file:" -ForegroundColor Yellow
Write-Host "  - OPENAI_API_KEY" -ForegroundColor Yellow
Write-Host "  - CLAUDE_API_KEY" -ForegroundColor Yellow
Write-Host "  - GEMINI_API_KEY`n" -ForegroundColor Yellow

python tests/test_call_models.py

if ($LASTEXITCODE -eq 0) {
    Write-Host "`nAll tests completed successfully!" -ForegroundColor Green
} else {
    Write-Host "`nSome tests failed or were skipped." -ForegroundColor Yellow
}
