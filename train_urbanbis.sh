#!/bin/bash
#SBATCH --job-name=insseg-lassm-ptv3-0
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=280G
#SBATCH --output=logs/train_urbanbis_stage2_%j.log
#SBATCH --error=logs/train_urbanbis_stage2_%j.err

ulimit -c 0

export ENV_DIR=/home/b6ae/bolezhang.b6ae/Pointcept
export CODE_DIR=/home/b6ae/bolezhang.b6ae/LaSSM
export SIF_FILE=$ENV_DIR/pytorch_24.08.sif
export DATA_DIR=/lus/lfs1aip2/projects/b6ae/datasets/UrbanBIS/processed_Stage2
export WEIGHT_DIR=/lus/lfs1aip2/projects/b6ae/datasets/UrbanBIS/weights

export WANDB_API_KEY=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
export PYTHONUNBUFFERED=1
export WANDB_MODE=online
export WANDB_DIR=/workspace/wandb_${SLURM_JOB_ID}

export TMPDIR=/dev/shm/tmp_${SLURM_JOB_ID:-$(date +%s)}
mkdir -p $TMPDIR

# 🚀 新增：告诉 Triton 把缓存写到不限容量的 Lustre 盘！
export TRITON_CACHE_DIR=/lus/lfs1aip2/projects/b6ae/bolezhang.b6ae/.triton_cache

CONFIG_NAME="insseg-lassm-ptv3-0" 
EXP_NAME="insseg-lassm-ptv3-0"

apptainer exec --nv \
  --cleanenv \
  --containall \
  -B $CODE_DIR:/workspace \
  -B $ENV_DIR:$ENV_DIR \
  -B $DATA_DIR:/datasets/UrbanBIS/processed_Stage2 \
  -B $WEIGHT_DIR:$WEIGHT_DIR \
  -B /lus:/lus \
  -B $TMPDIR:/tmp \
  $SIF_FILE \
  bash -c "
    ulimit -c 0
    cd /workspace
    export PYTHONPATH=/workspace:$ENV_DIR/cumm:$ENV_DIR/spconv:\$PYTHONPATH
    export PYTHONUSERBASE=$ENV_DIR/.pip
    export PATH=$ENV_DIR/.pip/bin:\$PATH
    export WANDB_API_KEY=$WANDB_API_KEY
    
    # 🚀 绝对暴力：直接在容器内部指定无限容量的 Lustre 盘作为缓存区！
    export TRITON_CACHE_DIR=/lus/lfs1aip2/projects/b6ae/bolezhang.b6ae/.triton_cache
    export CUDA_LAUNCH_BLOCKING=1
    
    sh scripts/train.sh -g 1 -d UrbanBIS -c $CONFIG_NAME -n $EXP_NAME
  "
  
rm -rf $TMPDIR
