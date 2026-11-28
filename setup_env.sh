#!/usr/bin/env bash

set -eo pipefail

ENV_NAME=mls-asr

#check that conda is installed
if ! command -v conda >/dev/null 2>&1; then
    echo "Please install Miniconda or Anaconda first."
    exit 1
fi

eval "$(conda shell.bash hook)"

#create the python environment if it doesn't exist
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "Environment $ENV_NAME already exists"
else
    conda create -y -n "$ENV_NAME" \
        --override-channels -c conda-forge python=3.11
fi

conda activate "$ENV_NAME"

#install PyTorch with CUDA support
python -m pip install torch==2.10.0 \
    --index-url https://download.pytorch.org/whl/cu128

#install remaining dependencies
python -m pip install transformers==5.0.0 \
    numpy safetensors huggingface_hub

#download the ASR model
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('zai-org/GLM-ASR-Nano-2512'))"

echo ""
echo "Setup complete."
echo "Activate the environment with:"
echo "conda activate $ENV_NAME"