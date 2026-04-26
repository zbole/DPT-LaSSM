#!/bin/bash
#SBATCH --job-name=test-lassm-ptv3-0
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=280G
#SBATCH --output=logs/test_urbanbis_stage2_%j.log
#SBATCH --error=logs/test_urbanbis_stage2_%j.err

ulimit -c 0

export ENV_DIR=/home/b6ae/bolezhang.b6ae/Pointcept
export CODE_DIR=$SLURM_SUBMIT_DIR
export SIF_FILE=$ENV_DIR/pytorch_24.08.sif
export DATA_DIR=/lus/lfs1aip2/projects/b6ae/datasets/UrbanBIS/processed_Stage2
export WEIGHT_DIR=/lus/lfs1aip2/projects/b6ae/datasets/UrbanBIS/weights

# 测试阶段通常不需要强依赖 WandB，但保留这些环境变量不会有坏处
export WANDB_API_KEY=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
export PYTHONUNBUFFERED=1
export WANDB_MODE=online
export WANDB_DIR=/workspace/wandb_${SLURM_JOB_ID}

export TMPDIR=/dev/shm/tmp_${SLURM_JOB_ID:-$(date +%s)}
mkdir -p $TMPDIR

export TRITON_CACHE_DIR=/lus/lfs1aip2/projects/b6ae/bolezhang.b6ae/.triton_cache

CONFIG_NAME="insseg-lassm-ptv3-0" 
EXP_NAME="insseg-lassm-ptv3-0"

# 🚀 核心修改 1：指定你要测试的权重文件路径 (相对于 /workspace)
WEIGHT_PATH="model_last"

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
    
    export TRITON_CACHE_DIR=/lus/lfs1aip2/projects/b6ae/bolezhang.b6ae/.triton_cache
    
    # 🚀 核心修改 2：调用 test.sh，并传入 -w 指定权重
    sh scripts/train.sh -g 1 -d UrbanBIS -c eval_only -n insseg-lassm-ptv3-0 --resume true
  "
  
rm -rf $TMPDIR