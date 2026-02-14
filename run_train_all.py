"""
批量训练5个模型的脚本
对 multhRGB78 数据集依次训练：
  1. 改进 DeepLabV3+ (deeplabv3p_mobilenet)
  2. 原始 DeepLabV3+ (deeplabv3p_xception)
  3. HRNet (hrnet_w18)
  4. UNet (unet_vgg)
  5. Segformer (segformer_b0)

用法: python run_train_all.py
      python run_train_all.py --models deeplabv3p_mobilenet deeplabv3p_xception
      python run_train_all.py --epochs 100
"""
import datetime
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from functools import partial
import argparse
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from torch.utils.data import DataLoader
from PIL import Image

from nets.segformer import SegFormer
from nets.training import get_lr_scheduler, set_optimizer_lr, weights_init
from nets.unet import Unet
from nets.hrnet import HRnet
from nets.deeplabv3_plus import DeepLab

from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import SegmentationDataset, seg_dataset_collate
from utils.utils import seed_everything, worker_init_fn
from utils.utils_fit import fit_one_epoch


def calculate_class_weights(dataset_path, num_classes):
    class_counts = np.zeros(num_classes)
    mask_dir = os.path.join(dataset_path, "masks")
    for file in os.listdir(mask_dir):
        mask = np.array(Image.open(os.path.join(mask_dir, file)))
        for cls in range(num_classes):
            class_counts[cls] += np.sum(mask == cls)
    class_weights = np.median(class_counts) / (class_counts + 1e-6)
    return class_weights.astype(np.float32)


def create_model(model_name, num_classes, pretrained=False):
    prefix = model_name.split("_")[0]
    variant = model_name.split("_")[1] if len(model_name.split("_")) > 1 else None

    if prefix == "segformer":
        return SegFormer(num_classes=num_classes, phi=variant, pretrained=pretrained, rgbd=False)
    elif prefix == "deeplabv3p":
        return DeepLab(num_classes=num_classes, backbone=variant, downsample_factor=16, pretrained=pretrained)
    elif prefix == "unet":
        return Unet(num_classes=num_classes, pretrained=pretrained, backbone=variant)
    elif prefix == "hrnet":
        return HRnet(num_classes=num_classes, backbone=variant, pretrained=pretrained)
    else:
        raise ValueError(f"不支持的模型: {model_name}")


def train_one_model(model_name, VOCdevkit_path, num_classes, name_classes,
                    input_shape, epochs, batch_size, seed_val):
    print("=" * 70)
    print(f"  开始训练模型: {model_name}")
    print(f"  数据集: {VOCdevkit_path}, 输入尺寸: {input_shape}, Epochs: {epochs}")
    print("=" * 70)

    seed_everything(seed_val)
    Cuda = torch.cuda.is_available()
    device = torch.device('cuda' if Cuda else 'cpu')
    print(f"  使用设备: {device}")

    # 创建模型
    model = create_model(model_name, num_classes, pretrained=False)
    weights_init(model)

    # 日志目录
    save_dir = f'logs/logs_{VOCdevkit_path}_{model_name}_{input_shape[0]}'
    time_str = datetime.datetime.strftime(datetime.datetime.now(), '%Y_%m_%d_%H_%M_%S')
    log_dir = os.path.join(save_dir, "loss_" + time_str)
    loss_history = LossHistory(log_dir, model, input_shape=input_shape)

    # 训练设置
    if Cuda:
        model_train = torch.nn.DataParallel(model)
        cudnn.benchmark = True
        model_train = model_train.cuda()
    else:
        model_train = model

    # 读取数据集
    with open(os.path.join(VOCdevkit_path, "train.txt"), "r") as f:
        train_lines = f.readlines()
    with open(os.path.join(VOCdevkit_path, "val.txt"), "r") as f:
        val_lines = f.readlines()
    num_train = len(train_lines)
    num_val = len(val_lines)
    print(f"  训练集: {num_train}, 验证集: {num_val}")

    # 类别权重
    cls_weights = calculate_class_weights(VOCdevkit_path, num_classes)
    print(f"  类别权重: {cls_weights}")

    # 优化器
    Init_lr = 2e-3
    Min_lr = Init_lr * 0.01
    optimizer_type = "adamw"
    nbs = 16
    lr_limit_max = 1e-4
    lr_limit_min = 3e-5
    Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
    Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

    optimizer = optim.AdamW(model.parameters(), Init_lr_fit, betas=(0.9, 0.999), weight_decay=5e-4)
    lr_scheduler_func = get_lr_scheduler('cos', Init_lr_fit, Min_lr_fit, epochs)

    # 数据集
    train_dataset = SegmentationDataset(train_lines, input_shape, num_classes, True, VOCdevkit_path, False, False)
    val_dataset = SegmentationDataset(val_lines, input_shape, num_classes, False, VOCdevkit_path, False, False)

    gen = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, num_workers=0,
                     pin_memory=True, drop_last=True, collate_fn=seg_dataset_collate,
                     worker_init_fn=partial(worker_init_fn, rank=0, seed=seed_val))
    gen_val = DataLoader(val_dataset, shuffle=True, batch_size=batch_size, num_workers=0,
                         pin_memory=True, drop_last=True, collate_fn=seg_dataset_collate,
                         worker_init_fn=partial(worker_init_fn, rank=0, seed=seed_val))

    epoch_step = num_train // batch_size
    epoch_step_val = num_val // batch_size

    eval_callback = EvalCallback(model, input_shape, num_classes, name_classes,
                                 val_lines, VOCdevkit_path, log_dir, Cuda,
                                 eval_flag=True, period=5)
    eval_callback.show_config(
        num_classes=num_classes, model_name=model_name, input_shape=input_shape,
        UnFreeze_Epoch=epochs, Unfreeze_batch_size=batch_size,
        Init_lr=Init_lr, Min_lr=Min_lr, optimizer_type=optimizer_type,
        num_train=num_train, num_val=num_val
    )

    # 训练循环
    for epoch in range(epochs):
        set_optimizer_lr(optimizer, lr_scheduler_func, epoch)
        fit_one_epoch(model_train, model, loss_history, eval_callback, optimizer,
                      epoch, epoch_step, epoch_step_val, gen, gen_val, epochs, Cuda,
                      dice_loss=True, focal_loss=True, cls_weights=cls_weights,
                      num_classes=num_classes, fp16=False, scaler=None,
                      save_period=5, local_rank=0, aux_branch=False,
                      log_dir=log_dir, dual=False, leveset_loss=False)

    loss_history.writer.close()
    print(f"\n  模型 {model_name} 训练完成! 权重保存在: {log_dir}\n")
    return log_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='批量训练分割模型')
    parser.add_argument('--models', nargs='+', default=None,
                        help='要训练的模型列表，默认训练全部5个')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=2, help='批次大小')
    parser.add_argument('--seed', type=int, default=11, help='随机种子')
    args = parser.parse_args()

    # 5个对比模型
    ALL_MODELS = [
        "deeplabv3p_mobilenet",   # 改进 DeepLabV3+ (Ours)
        "deeplabv3p_xception",    # 原始 DeepLabV3+
        "hrnet_w18",              # HRNet
        "unet_vgg",               # UNet
        "segformer_b0",           # Segformer
    ]

    models_to_train = args.models if args.models else ALL_MODELS

    # 公共参数
    VOCdevkit_path = "multhRGB78"
    num_classes = 2
    name_classes = ["Crop Rows", "Non-Crop Rows"]
    input_shape = [256, 256]

    results = {}
    for model_name in models_to_train:
        print(f"\n{'#' * 70}")
        print(f"# 训练模型 {models_to_train.index(model_name)+1}/{len(models_to_train)}: {model_name}")
        print(f"{'#' * 70}")
        try:
            log_dir = train_one_model(
                model_name, VOCdevkit_path, num_classes, name_classes,
                input_shape, args.epochs, args.batch_size, args.seed
            )
            results[model_name] = {"status": "成功", "log_dir": log_dir}
        except Exception as e:
            print(f"  训练 {model_name} 失败: {e}")
            import traceback
            traceback.print_exc()
            results[model_name] = {"status": f"失败: {e}"}

    # 打印汇总
    print("\n" + "=" * 70)
    print("  训练汇总")
    print("=" * 70)
    for name, info in results.items():
        print(f"  {name:30s} -> {info['status']}")
        if 'log_dir' in info:
            print(f"    权重路径: {info['log_dir']}")
    print("=" * 70)
