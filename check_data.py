import numpy as np
import os
import glob
from tqdm import tqdm

# 路径指向你新生成的 Stage 2 数据
data_root = "/lus/lfs1aip2/projects/b6ae/datasets/UrbanBIS/processed_Stage2"
# 建筑物的类别 ID (假设在你的配置中 Building 是 6)
BUILDING_CLASS_ID = 6 

def check_dataset_density(split='train'):
    path = os.path.join(data_root, split, "**", "segment.npy")
    files = glob.glob(path, recursive=True)
    
    print(f"🔍 正在扫描 {split} 集合，共 {len(files)} 个样本...")
    
    results = []
    
    for f in tqdm(files):
        # 加载语义标签
        try:
            sem = np.load(f)
            total_pts = sem.shape[0]
            # 计算建筑物点的数量
            building_pts = np.sum(sem == BUILDING_CLASS_ID)
            ratio = (building_pts / total_pts) * 100
            
            results.append({
                'name': os.path.basename(os.path.dirname(f)),
                'ratio': ratio,
                'total': total_pts
            })
        except Exception as e:
            continue

    # 排序并分析
    results.sort(key=lambda x: x['ratio'], reverse=True)
    
    ratios = [r['ratio'] for r in results]
    empty_samples = sum(1 for r in ratios if r == 0)
    
    print(f"\n--- {split} 统计报告 ---")
    print(f"📊 平均建筑物点占比: {np.mean(ratios):.2f}%")
    print(f"📉 完全不含建筑物的样本数: {empty_samples} / {len(files)} ({(empty_samples/len(files))*100:.2f}%)")
    print(f"🔝 占比最高的 3 个样本: {results[:3]}")
    print(f"🛑 占比为 0 的样本示例: {[r['name'] for r in results if r['ratio'] == 0][:5]}")

if __name__ == "__main__":
    check_dataset_density('train')
    check_dataset_density('val')