#!/bin/bash

# Activate the virtual environment
source ~/miniconda3/bin/activate vgdl

cd EMPA_demo/vgdl
python -m vgdl.run_EMPA --make_movie=$2 --game_name=$1
