#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
shopt -s failglob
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
check=0
skip=0
training_args=()
for arg in "$@"; do
    case "$arg" in
        --skip-processing) skip=1 ;;
        --check) check=1 ;;
        *) training_args+=("$arg") ;;
    esac
done

if (( skip )); then
    echo "Skipping image processing. Using processed Dataset/Images."
    if (( check )); then
        "$py" -B -c '
import sys
sys.path.insert(0, "python files")
from train_computer_vision import select_images, MODEL
train, test = select_images()
print("Available images:", len(train), "training,", len(test), "test. Model:", MODEL)
'
        exit 0
    fi
    exec "$py" -B "python files/train_computer_vision.py" "${training_args[@]}"
fi

"$py" -B -c 'import numpy, scipy, PIL, pydicom, torch; print("CUDA:", torch.cuda.is_available())'
# Stream one path at a time. Load Python and its libraries only once.
{
    for file in Datasets/Images/L-CC/*.dcm;   do printf '%s\n' "$file"; done
    for file in Datasets/Images/R-CC/*.dcm;   do printf '%s\n' "$file"; done
    for file in Datasets/Images/L-MLO/*.dcm;  do printf '%s\n' "$file"; done
    for file in Datasets/Images/R-MLO/*.dcm;  do printf '%s\n' "$file"; done
    for file in Datasets/Heatmap/L-CC/*.png;  do printf '%s\n' "$file"; done
    for file in Datasets/Heatmap/R-CC/*.png;  do printf '%s\n' "$file"; done
    for file in Datasets/Heatmap/L-MLO/*.png; do printf '%s\n' "$file"; done
    for file in Datasets/Heatmap/R-MLO/*.png; do printf '%s\n' "$file"; done
} | "$py" -B -u -c '
import sys
sys.path.insert(0, "python files")
from image_processing import process_image

if sys.argv[1] == "1":
    from train_computer_vision import MODEL
    from pathlib import Path
    paths = [Path(line.strip()) for line in sys.stdin]
    if not paths or not all(p.is_file() for p in paths):
        sys.exit("Missing inputs")
    print("Input files:", len(paths), "Model:", MODEL)
else:
    from train_computer_vision import track, console
    files = [line.strip() for line in sys.stdin]
    for path in track(files, "Preparing images"):
        process_image(path)
    console.print(f"[green]Processed {len(files)} files[/]")
' "$check"

if [[ "$check" == 0 ]]; then
    "$py" -B "python files/train_computer_vision.py" "${training_args[@]}"
fi
