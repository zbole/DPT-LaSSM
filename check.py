import os
import numpy as np

# 🚀 指向你的 Stage 2 验证集目录
VAL_DIR = "/lus/lfs1aip2/projects/b6ae/datasets/UrbanBIS/processed_Stage2/val"
BUILDING_CLASS_ID = 6

def check_val_set():
    if not os.path.exists(VAL_DIR):
        print(f"❌ 找不到目录: {VAL_DIR}")
        return

    scenes = [d for d in os.listdir(VAL_DIR) if os.path.isdir(os.path.join(VAL_DIR, d))]
    print(f"=======================================================")
    print(f"🚀 开始全盘扫描 Val 集合 (共 {len(scenes)} 个场景)")
    print(f"=======================================================\n")

    scenes_with_buildings = 0
    total_building_pts = 0
    total_valid_instances = 0

    print("--- 🏢 以下场景发现了建筑物 (Class 6) ---")
    
    for scene in scenes:
        scene_dir = os.path.join(VAL_DIR, scene)
        seg_path = os.path.join(scene_dir, "segment.npy")
        inst_path = os.path.join(scene_dir, "instance.npy")

        if not (os.path.exists(seg_path) and os.path.exists(inst_path)):
            continue

        seg = np.load(seg_path)
        inst = np.load(inst_path)

        # 1. 找出所有属于 Building 的点
        building_mask = (seg == BUILDING_CLASS_ID)
        num_bldg_pts = np.sum(building_mask)

        # 如果这个街区有建筑物，我们才打印细节
        if num_bldg_pts > 0:
            scenes_with_buildings += 1
            total_building_pts += num_bldg_pts

            # 2. 看看这些建筑点，对应的 instance ID 是什么？
            # 排除背景/忽略类 (通常是 <= 0 的值，比如 0 或 -1)
            bldg_insts = inst[building_mask]
            unique_valid_insts = np.unique(bldg_insts[bldg_insts > 0])
            num_valid_insts = len(unique_valid_insts)
            total_valid_instances += num_valid_insts

            print(f"✅ 场景: {scene:<12} | 建筑点数: {num_bldg_pts:<8} | 独立建筑实例数: {num_valid_insts}")
            if num_valid_insts > 0:
                # 只打印前 5 个实例 ID 看看长什么样
                preview = unique_valid_insts[:5]
                print(f"   👉 实例 ID 预览: {preview}{' ...' if num_valid_insts > 5 else ''}")
            else:
                print(f"   ⚠️ 警告: 点是建筑，但实例 ID 全是无效值 (如 -1 或 0)！: {np.unique(bldg_insts)}")

    print("\n================ 📊 最终汇总报告 ================")
    print(f"总计扫描场景数     : {len(scenes)}")
    print(f"含有建筑的场景数   : {scenes_with_buildings}")
    print(f"验证集建筑点总数   : {total_building_pts}")
    print(f"验证集建筑实例总数 : {total_valid_instances}")
    print("=================================================")

    if scenes_with_buildings == 0:
        print("\n🚨 破案了：你的整个 Val 集合里，居然一栋建筑都没有！")
        print("💡 解决方案：去修改 data split 划分，或者直接在评测时用 test 集合！")
    elif total_valid_instances == 0:
        print("\n🚨 破案了：Val 集合里有建筑点，但是它们的实例 ID 丢了（全被洗成了 -1 或 0）！")
        print("💡 解决方案：需要检查生成这批 Val 数据时的预处理脚本逻辑。")
    else:
        print("\n✅ 数据极其健康！如果 Pointcept 还是报 0 个 GT，那就是 Transform 管道把它们误杀了！")

if __name__ == '__main__':
    check_val_set()