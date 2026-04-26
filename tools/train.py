"""
Main Training Script (with Precision Triton/GCC Hijack)
"""
import os
import sys

# =====================================================================
# 🚀 导师精准 Hack：纯 Python 动态生成驱动替身
# 只改路径，绝不破坏 Triton 自身对象结构！
# =====================================================================
try:
    custom_cuda_dir = "/tmp/custom_cuda_lib"
    os.makedirs(custom_cuda_dir, exist_ok=True)

    # 1. 寻找容器内真正的驱动文件
    possible_srcs = [
        "/.singularity.d/libs/libcuda.so.1",
        "/usr/local/cuda/compat/lib/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1"
    ]
    src_lib = None
    for src in possible_srcs:
        if os.path.exists(src):
            src_lib = src
            break

    if src_lib:
        # 2. 造假文件骗过检查
        target_so = os.path.join(custom_cuda_dir, "libcuda.so")
        target_so_1 = os.path.join(custom_cuda_dir, "libcuda.so.1")
        if not os.path.exists(target_so):
            os.symlink(src_lib, target_so)
        if not os.path.exists(target_so_1):
            os.symlink(src_lib, target_so_1)

        # 3. 【关键修正】只替换路径函数，不碰 __init__！
        import triton.backends.nvidia.driver as triton_driver
        def hacked_libcuda_dirs():
            return [custom_cuda_dir]
        triton_driver.libcuda_dirs = hacked_libcuda_dirs
        
        # 4. 强行篡改 GCC 编译时的库搜索路径
        os.environ["LIBRARY_PATH"] = custom_cuda_dir + ":" + os.environ.get("LIBRARY_PATH", "")
        
        print(f"✅ 精准劫持成功！已将 {src_lib} 映射为编译驱动。Triton 对象完好无损！")
    else:
        print("⚠️ 警告：未找到原生驱动！")
except Exception as e:
    print(f"⚠️ 劫持脚本异常: {e}")
# =====================================================================

# ---------------- 以下是 Pointcept 原本的训练代码 ----------------
from pointcept.engines.defaults import (
    default_argument_parser,
    default_config_parser,
    default_setup,
)
from pointcept.engines.train import TRAINERS
from pointcept.engines.launch import launch

def main_worker(cfg):
    cfg = default_setup(cfg)
    trainer = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
    trainer.train()

def main():
    args = default_argument_parser().parse_args()
    cfg = default_config_parser(args.config_file, args.options)

    launch(
        main_worker,
        num_gpus_per_machine=args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        cfg=(cfg,),
    )

if __name__ == "__main__":
    main()