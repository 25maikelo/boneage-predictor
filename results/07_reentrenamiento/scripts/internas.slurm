#!/bin/bash
#SBATCH -p q1
#SBATCH -J t6_interna
#SBATCH -n 4
#SBATCH -t 06:00:00
#SBATCH --output=results/07_reentrenamiento/registros/t6_interna_%j.out
module load anaconda3/2024.02
eval "$(conda shell.bash hook)"
conda activate boneage_gpu
cd /lustre/home/mlozano/boneage-predictor
python results/07_reentrenamiento/scripts/predicciones_internas.py "$@"
