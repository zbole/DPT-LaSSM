_base_ = ["../_base_/default_runtime.py"]

epoch = 1
eval_epoch = 1
# misc custom setting
batch_size = 2
num_worker = 6
empty_cache = False
enable_amp = False
evaluate = True
if evaluate:
    evaluate_interval = [(0, 1)]
find_unused_parameters = True

class_names = ['Terrain', 'Vegetation', 'Water', 'Bridge', 'Vehicle', 'Boat', 'Building']
class_ids = (0, 1, 2, 3, 4, 5, 6)
num_channels = 7
num_classes = 7
semantic_num_classes = 7
segment_ignore_index=(-1, 0, 1, 2, 3, 4, 5),
normalize = True

weight = '/lus/lfs1aip2/projects/b6ae/datasets/UrbanBIS/weights/model_best.pth'

# model settings
model = dict(
    type="LaSSM",
    backbone=dict(
        type='PT-v3m1',
        in_channels=13,
        order=('z', 'z-trans', 'hilbert', 'hilbert-trans'),
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(32, 64, 128, 256, 512),
        enc_num_head=(2, 4, 8, 16, 32),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        dec_depths=(2, 2, 2, 2),
        dec_channels=(64, 64, 128, 256),
        dec_num_head=(4, 4, 8, 16),
        dec_patch_size=(1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=False,
        upcast_softmax=False,
        pdnorm_bn=False,
        pdnorm_ln=False,
        pdnorm_decouple=True,
        pdnorm_adaptive=False,
        pdnorm_affine=True,
        pdnorm_conditions=('ScanNet', 'S3DIS', 'Structured3D', 'UrbanBIS')
    ),
    decoder=dict(
        type="LaSSMDecoder",
        num_class=semantic_num_classes,
        in_channel=64,
        num_blocks=[1, 1, 1, 1, 1, 1],
        d_model=256,
        use_score=False,
        attn_mask=True,
        normliaze=normalize,
        alpha=0.8,
        num_query=400,
        k=8,
        t_layer=0,
        order=["hilbert", "hilbert-trans"],
    ),
    criterion=dict(
        type='InstanceCriterion',
        matcher=dict(
            type='HungarianMatcher',
            costs=[
                dict(type='QueryClassificationCost', weight=0.5),
                dict(type='MaskBCECost', weight=1.0),
                dict(type='MaskDiceCost', weight=1.0),
                dict(type='BBoxCost', weight=1.0),]),
        loss_weight=[0.5, 1.0, 1.0, 1.0, 0.2],
        num_classes=semantic_num_classes,
        non_object_weight=0.1,
        fix_dice_loss_weight=False,
        iter_matcher=True,
        fix_mean_loss=True,),
    semantic_num_classes=semantic_num_classes,
    semantic_ignore_index=-1,
    segment_ignore_index=(-1, 0, 1, 2, 3, 4, 5),
    instance_ignore_index=-1,
    topk_insts=600,
    score_thr=0.0,
    npoint_thr=100,
    nms=True,
    normliaze=normalize,
)

# scheduler settings
optimizer = dict(type="AdamW", lr=0.0003, weight_decay=0.05)
scheduler = dict(type="PolyLR")

# dataset settings
dataset_type = 'DefaultDataset'
data_root = "/lus/lfs1aip2/projects/b6ae/datasets/UrbanBIS/processed_Stage2"

data = dict(
    # for the data, we need to load all categories
    num_classes=num_classes,
    ignore_label=-1,
    names=class_names,
    ids=class_ids,
    train=dict(
        type=dataset_type,
        split="train",
        data_root=data_root,
        transform=[
            dict(type="ToTensor"),
            dict(type="MeanShiftT"),
            dict(type="RandomDropoutT", dropout_ratio=0.2, dropout_application_ratio=0.5),
            dict(type="Mask3DRandomFlipT", p=0.5),
            dict(type="ElasticDistortionT", distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
            dict(type="RandomRotateT", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.95),
            dict(type="RandomRotateT", angle=[-1 / 24, 1 / 24], axis="x", p=0.5),
            dict(type="RandomRotateT", angle=[-1 / 24, 1 / 24], axis="y", p=0.5),
            dict(type="RandomScaleT", scale=[0.8, 1.2]),
            dict(type='SphereCropT', point_max=200000, mode='random'),
            dict(
                type="Copy",
                keys_dict={
                    "coord": "origin_coord",
                    "instance": "origin_instance",
                    "segment": "origin_segment",
                }
            ),
            dict(type="LoadSegFromDPT"),
            dict(
                type="GridSampleT",
                grid_size=0.02,
                hash_type="fnv",
                mode="train",
                return_grid_coord=True,
                return_inverse=True,
                keys=("coord", "color", "segfromdpt", "instance", "segment"),
            ),
            
            dict(
                type="InstanceParserT", 
                segment_ignore_index=(-1, 0, 1, 2, 3, 4, 5),
                instance_ignore_index=-1
            ),
            
            # 2. 完美的 Collect：直接拼接 3维 + 7维 = 10维！
            dict(
                type="Collect",
                keys=(
                    "coord", "origin_coord", "grid_coord", "segment", 
                    "origin_segment", "instance", "origin_instance",
                    "instance_centroid", "superpoint", "inverse",
                    "segfromdpt"
                ),
                # 🚀 导师级组合：按顺序把 3 维 color 和 7 维 segfromdpt 拼在一起！
                feat_keys=("coord", "color", "segfromdpt"),
                offset_keys_dict=dict(offset="coord", origin_offset="origin_coord"),
            )
        ],
        test_mode=False,
    ),

    val=dict(
        type=dataset_type,
        split="val",
        data_root=data_root,
        transform=[
            dict(type="ToTensor"),
            dict(type="MeanShiftT"),
            dict(
                type="Copy",
                keys_dict={
                    "coord": "origin_coord",
                    "instance": "origin_instance",
                    "segment": "origin_segment",
                }
            ),
            dict(type="LoadSegFromDPT"),
            dict(
                type="GridSampleT",
                grid_size=0.02,
                hash_type="fnv",
                mode="train",
                return_grid_coord=True,
                return_inverse=True,
                keys=("coord", "color", "segfromdpt", "instance", "segment"),
            ),
            
            dict(
                type="InstanceParserT", 
                segment_ignore_index=(-1, 0, 1, 2, 3, 4, 5),
                instance_ignore_index=-1
            ),
            
            # 2. 完美的 Collect：直接拼接 3维 + 7维 = 10维！
            dict(
                type="Collect",
                keys=(
                    "coord", "origin_coord", "grid_coord", "segment", 
                    "origin_segment", "instance", "origin_instance",
                    "instance_centroid", "superpoint", "inverse",
                    "segfromdpt"
                ),
                feat_keys=("coord", "color", "segfromdpt"),
                offset_keys_dict=dict(offset="coord", origin_offset="origin_coord"),
            )
        ],
        test_mode=False,
    ),
    
    test=dict(
        type=dataset_type,
        split="val",  # 依然保持用 val 的数据
        data_root=data_root,
        transform=[
            dict(type="ToTensor"),
            dict(type="MeanShiftT"),
            dict(
                type="Copy",
                keys_dict={
                    "coord": "origin_coord",
                    "instance": "origin_instance",
                    "segment": "origin_segment",
                }
            ),
            dict(type="LoadSegFromDPT"),
            dict(
                type="GridSampleT",
                grid_size=0.02,
                hash_type="fnv",
                mode="test", # 👈 注意这里改成了 test
                return_grid_coord=True,
                return_inverse=True,
                keys=("coord", "color", "segfromdpt", "instance", "segment"),
            ),
            
            dict(
                type="InstanceParserT", 
                segment_ignore_index=(-1, 0, 1, 2, 3, 4, 5),
                instance_ignore_index=-1
            ),
            
            dict(
                type="Collect",
                keys=(
                    "coord", "origin_coord", "grid_coord", "segment", 
                    "origin_segment", "instance", "origin_instance",
                    "instance_centroid", "superpoint", "inverse",
                    "segfromdpt"
                ),
                feat_keys=("coord", "color", "segfromdpt"),
                offset_keys_dict=dict(offset="coord", origin_offset="origin_coord"),
            )
        ],
        test_mode=True, # 👈 注意这里改成了 True
    ),
)

hooks = [
    dict(type="CustomCheckpointLoader", keywords="module.", replacement="module."),
    dict(type="IterationTimer", warmup_iter=2),
    dict(
        type="CustomInformationWriter", 
        interval=50,
        key=("loss"),
    ),
    dict(
        type="SPInsEvaluator",
        segment_ignore_index=(-1, 0, 1, 2, 3, 4, 5),
        semantic_ignore_index=(-1,),
        instance_ignore_index=-1,
    ),
    dict(type="CustomCheckpointSaver", save_freq=None),
]

# Tester
test = dict(type="InsSegTester", verbose=True)