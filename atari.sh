#!/bin/bash

# Activate the virtual environment
source ~/miniconda3/bin/activate atari

cd atari
cd VGEngine
python setup.py install
cd ../VGTranspiler

python run.py --_game_name=$1  --_timesteps=30000 --_seed=0 --_tag='demo' --make_movie=$2
