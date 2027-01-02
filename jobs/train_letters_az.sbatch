#!/bin/bash
#SBATCH --job-name=sanket_az
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
python -c "import sklearn, numpy; print('sklearn', sklearn.__version__, 'numpy', numpy.__version__)"

D=data/alphabet_data/alphabet_landmarks.npz
# 1) reproduce the local baseline first (expect about 0.975)
python scripts/train_letters.py --dataset $D --dataset-only --classes A-Z --feature dist_xyz --model mlp --no-mirror-aug --seed 0 --out models/letters/az_dist_mlp_s0
# 2) small sweep: coordinate and bone features need mirror augmentation (on by default)
for F in xyz63 bones_xyz rot_aligned; do
  python scripts/train_letters.py --dataset $D --dataset-only --classes A-Z --feature $F --model mlp --seed 0 --out models/letters/az_${F}_mlp_s0
done
python scripts/train_letters.py --dataset $D --dataset-only --classes A-Z --feature dist_xyz --model knn --no-mirror-aug --seed 0 --out models/letters/az_dist_knn_s0
echo "ALL DONE"
