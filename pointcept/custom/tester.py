import os
import time
import numpy as np
import torch
import pointcept.utils.comm as comm
# 🚀 修复1：TESTERS 其实和 TesterBase 住在同一个地方！
from pointcept.engines.test import TesterBase, TESTERS
from pointcept.utils.misc import AverageMeter, make_dirs

try:
    from pointcept.models.lassm.utils import process_instance, process_label
except ImportError:
    pass

@TESTERS.register_module()
class InsSegTester(TesterBase):
    def __init__(
            self, cfg, model=None, segment_ignore_index=(-1,0,1), 
            semantic_ignore_index=(-1,), instance_ignore_index=-1, 
            test_loader=None, verbose=False,    
        ):
        super().__init__(cfg, model, test_loader, verbose)
        self.segment_ignore_index = segment_ignore_index
        self.semantic_ignore_index = semantic_ignore_index
        self.instance_ignore_index = instance_ignore_index
        
        # 🚀 修复2：保留全量类别名称，防止 hook.py 里的悲剧重演！
        self.valid_class_names = self.cfg.data.names
        
        self.overlaps = np.append(np.arange(0.5, 0.95, 0.05), 0.25)
        self.min_region_sizes = 100
        self.distance_threshes = float("inf")
        self.distance_confs = -float("inf")

    # 🚀 修复3：安全重写实例匹配函数，彻底排雷 IndexError！
    def associate_instances(self, pred, segment, instance):
        gt_instances = []
        pred_instances = []
        
        # 你的 7 维全量类别大名单
        full_class_names = ['Terrain', 'Vegetation', 'Water', 'Bridge', 'Vehicle', 'Boat', 'Building']
        
        # --- 提取 GT ---
        unique_instances = torch.unique(instance)
        for inst_id in unique_instances:
            if inst_id == self.instance_ignore_index:
                continue
            mask = (instance == inst_id)
            sem_id = segment[mask][0].item()
            
            if sem_id in self.segment_ignore_index:
                continue
                
            class_name = full_class_names[sem_id] if sem_id < len(full_class_names) else "Unknown"
                
            gt_instances.append({
                "instance_id": inst_id.item(),
                "segment_id": sem_id,
                "label_id": sem_id,
                "class_name": class_name,
                "mask": mask.cpu().numpy()
            })
            
        # --- 提取 Pred ---
        if "pred_masks" in pred:
            for i in range(len(pred["pred_classes"])):
                sem_id = pred["pred_classes"][i]
                class_name = full_class_names[sem_id] if sem_id < len(full_class_names) else "Unknown"
                    
                pred_instances.append({
                    "segment_id": sem_id,
                    "label_id": sem_id,
                    "class_name": class_name,
                    "conf": pred["pred_scores"][i],
                    "mask": pred["pred_masks"][i]
                })
                
        return gt_instances, pred_instances

    def test(self):
        assert self.test_loader.batch_size == 1
        self.logger.info(">>>>>>>>>>>>>>>> Start Test >>>>>>>>>>>>>>>>")
        if comm.is_main_process():
            print("valid_class_names:", self.valid_class_names)
            print("class2id: ", self.test_loader.dataset.class2id)

        batch_time = AverageMeter()
        self.model.eval()

        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)

        if "test" not in self.cfg.data.test.split:
            make_dirs(os.path.join(save_path, "val"))
            make_dirs(os.path.join(save_path, "val", "predicted_masks"))
        else:
            make_dirs(os.path.join(save_path, "submit"))
            make_dirs(os.path.join(save_path, "submit", "predicted_masks"))
                
        comm.synchronize()
        scenes = []
        
        # inference
        for idx, data_dict in enumerate(self.test_loader):
            end = time.time()
            data_dict = data_dict[0]
            data = data_dict.pop("data_dict")
            input_dict = data
            segment = data_dict.pop("segment")
            instance = data_dict.pop("instance")
            data_name = data_dict.pop("name")
            pred_save_path = os.path.join(save_path, "{}_pred.npy".format(data_name))
            
            if os.path.isfile(pred_save_path):
                self.logger.info("{}/{}: {}, loaded pred.".format(idx + 1, len(self.test_loader), data_name))
                pred = np.load(pred_save_path, allow_pickle=True).item()
            else:
                for key in input_dict.keys():
                    if isinstance(input_dict[key], torch.Tensor):
                        input_dict[key] = input_dict[key].cuda(non_blocking=True)
                with torch.no_grad():
                    pred = self.model(input_dict)
                np.save(pred_save_path, pred)

            if "test" not in self.cfg.data.test.split:
                loss = pred.get("loss", torch.tensor(0.0))
                batch_time.update(time.time() - end)
                self.logger.info(
                    "Test: {} [{}/{}]-Num {} Batch {:.3f} Loss {:.4f} ".format(
                        data_name, idx + 1, len(self.test_loader), segment.size, batch_time.val, loss.item()
                    )
                )

                # 确保进入安全的 associate_instances
                gt_instances, pred_instance = self.associate_instances(pred, segment, instance)
                scenes.append(dict(gt=gt_instances, pred=pred_instance))
                
            torch.cuda.empty_cache()

        if "test" not in self.cfg.data.test.split:
            self.logger.info("Syncing ...")
            comm.synchronize()
            scenes_sync = comm.gather(scenes, dst=0)
            if comm.is_main_process():
                scenes = [scene for scenes_ in scenes_sync for scene in scenes_]
                
                # 🚀 最终的开奖环节！
                if hasattr(self, 'evaluate_matches'):
                    ap_scores = self.evaluate_matches(scenes)
                    self.print_results(ap_scores)
                else:
                    self.logger.info("evaluate_matches method not found in base class, skipping AP print.")