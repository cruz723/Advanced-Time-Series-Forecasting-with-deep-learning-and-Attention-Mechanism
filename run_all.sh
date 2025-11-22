#!/bin/bash
python data.py
python train.py --quick --epochs 3
python evaluate.py
