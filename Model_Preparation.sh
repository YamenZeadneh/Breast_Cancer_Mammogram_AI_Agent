#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export PYTHONDONTWRITEBYTECODE=1

# PowerShell's bash may be WSL while CUDA PyTorch is installed on Windows.
if [[ -n "${PYTHON_BIN:-}" ]]; then
    py="$PYTHON_BIN"
elif command -v wslpath >/dev/null && command -v cmd.exe >/dev/null; then
    local_app="$(wslpath -u "$(cmd.exe /d /c 'echo %LOCALAPPDATA%' | tr -d '\r')")"
    py="$local_app/Python/bin/python.exe"
    [[ -x "$py" ]] || py=python.exe
elif command -v python >/dev/null; then
    py=python
else
    py=python3
fi

if [[ -t 1 ]]; then
    export CV_TTY=1 PYTHONIOENCODING=utf-8
    export WSLENV="CV_TTY:PYTHONIOENCODING${WSLENV:+:$WSLENV}"
fi
exec "$py" -B -u "python files/computer_vision.py" "$@"
