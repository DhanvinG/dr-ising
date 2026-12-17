# Builds the Python environment for the project.
# Usage:  .\scripts\setup_env.ps1 -VenvDir <short path>
# The venv must live on a SHORT path: Windows long-path support is off on this
# machine and PyTorch's files exceed 260 characters under a deep folder.
param(
    [Parameter(Mandatory = $true)][string]$VenvDir
)
# Note: do not set $ErrorActionPreference = 'Stop' here. git writes progress to stderr,
# which Windows PowerShell 5.1 turns into a terminating error when output is redirected.

if (-not (Test-Path "$VenvDir\Scripts\python.exe")) { python -m venv $VenvDir }
$py = "$VenvDir\Scripts\python.exe"

& $py -m pip install --upgrade pip
# GPU build of PyTorch (CUDA 12.6 wheels).
& $py -m pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126
# Core scientific stack + solver named in the proposal.
& $py -m pip install `
    "numpy>=2.0" pandas openpyxl pyarrow pyyaml scipy scikit-learn scikit-image `
    opencv-python-headless numba xgboost PyMaxflow ortools matplotlib tqdm pytest `
    huggingface_hub "simulated-bifurcation==2.0.0"
# MAPLES-DR toolkits, pinned to the commits current on 2026-12-14.
& $py -m pip install "git+https://github.com/ClementPla/fundus-data-toolkit@a04db3cd28f0a95b950128cc3d0bbd781e8cace2"
& $py -m pip install "git+https://github.com/ClementPla/fundus-lesions-toolkit@c1cc42416285ee486ad04c298d6d418c57e7e147"
# fundus-vessels-toolkit does not build at f725f502 (Cython error); only its released checkpoint is used,
# loaded through segmentation-models-pytorch (see DEVIATIONS.md item 9).
& $py -m pip install segmentation-models-pytorch

& $py -m pip freeze | Out-File -Encoding utf8 "$PSScriptRoot\..\requirements.lock.txt"
"SETUP DONE"
