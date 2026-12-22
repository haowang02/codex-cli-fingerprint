# Find Python 3.8+, then download and run codex_fingerprint.py with the given arguments.
# Keep this file ASCII-only: Windows PowerShell 5.1 may misread other characters.

$url = 'https://raw.githubusercontent.com/haowang02/codex-cli-fingerprint/main/codex_fingerprint.py'
$env:PYTHON_MANAGER_AUTOMATIC_INSTALL = 'false'  # Probing must not install Python.

foreach ($app in Get-Command python, py, python3 -CommandType Application -All -ErrorAction Ignore) {
    $flags = @(if ($app.Name -like 'py.*') { '-3' })
    # Actually run it: "python" may be the Microsoft Store placeholder.
    & $app.Path @flags -c 'import sys; sys.exit(sys.version_info < (3, 8))' 2>$null
    if ($LASTEXITCODE -ne 0) { continue }

    # Use a file: piping through Windows PowerShell 5.1 corrupts UTF-8.
    $file = Join-Path ([IO.Path]::GetTempPath()) "codex_fingerprint_$PID.py"
    try {
        Invoke-WebRequest $url -OutFile $file -UseBasicParsing -ErrorAction Stop
        & $app.Path @flags $file @args
        exit $LASTEXITCODE
    } catch {
        Write-Host "Failed to run codex_fingerprint.py: $_"
        exit 1
    } finally {
        Remove-Item $file -ErrorAction Ignore
    }
}

Write-Host 'Python 3.8+ not found. Install it from https://www.python.org/downloads/'
exit 1
