#!/usr/bin/env bash

set -e
cd "$(dirname "$0")"

#build CUDA kernels unless using the PyTorch backend
if [[ " $* " != *" --cuda none "* && " $* " != *" --cuda=none "* ]]; then
    make -s lib
fi

#run inference
python benchmark.py "$@"