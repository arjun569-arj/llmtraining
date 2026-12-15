@echo off
REM MedTune Studio - setup + launch on Windows with an NVIDIA GPU.
REM Run from the medtune_studio folder:  setup_windows.bat
REM It also repairs a CPU-only PyTorch install automatically.
REM CUDA build of PyTorch: cu126 suits most GPUs; use cu128 for RTX 50-series.
set CUDA_TAG=cu126
set HF_HUB_DISABLE_SYMLINKS_WARNING=1

if not exist .venv (
    python -m venv .venv || (echo Python not found on PATH. Install Python 3.11 or 3.12 from python.org & exit /b 1)
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
    pip install -q -r requirements.txt
)

REM ---- make sure PyTorch can use the GPU ----------------------------------------
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>nul
if errorlevel 1 (
    where nvidia-smi >nul 2>nul || (
        echo.
        echo No NVIDIA driver found ^(nvidia-smi missing^). Training needs an NVIDIA GPU with its driver installed.
        echo Install the latest driver from https://www.nvidia.com/Download/index.aspx then run this script again.
        pause & exit /b 1
    )
    echo.
    echo PyTorch cannot see the GPU. Installing the CUDA build of PyTorch ^(%CUDA_TAG%^)...
    pip uninstall -y torch torchvision torchaudio
    pip install torch --index-url https://download.pytorch.org/whl/%CUDA_TAG% || (
        echo.
        echo Could not install the CUDA build of PyTorch for this Python version:
        python --version
        echo Use Python 3.11 or 3.12: delete the .venv folder, install Python 3.12 from python.org,
        echo and run this script again.
        pause & exit /b 1
    )
)

REM ---- Triton (GPU compiler) - PyTorch does not ship it on Windows ---------------------
REM Optional: the app runs without it, but some models and library versions ask for it.
REM triton-windows must match the PyTorch version (2.6 -> 3.2, 2.7 -> 3.3 ... 2.10 -> 3.6).
for /f %%v in ('python -c "import torch;m=int(torch.__version__.split('.')[1]);print('3.%%d' %% (max(m-4,1)+1) if m>=6 else '3.2')"') do set TRITON_CAP=%%v
python -c "import triton" 2>nul
if errorlevel 1 (
    echo.
    echo Installing triton-windows ^(below %TRITON_CAP%^) to match PyTorch...
    pip uninstall -y triton >nul 2>nul
    pip install -U "triton-windows<%TRITON_CAP%" || (
        echo Could not install triton-windows. MedTune Studio still works without it ^(it runs uncompiled^).
    )
    python -c "import triton" 2>nul || (
        echo Triton did not load. If you saw "DLL load failed", install the latest Visual C++ Redistributable:
        echo https://aka.ms/vs/17/release/vc_redist.x64.exe
    )
)

python -c "import torch; ok=torch.cuda.is_available(); print('PyTorch', torch.__version__, '| CUDA', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0) if ok else 'NOT DETECTED')"
python app.py
