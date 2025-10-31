#!/bin/bash

# install uv if not already installed
if ! command -v uv > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# sync (aka install) the virtual environment
venv=$(realpath .venv)
uv sync

# for slurm logs
mkdir -p slogs 