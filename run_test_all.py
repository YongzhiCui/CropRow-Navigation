"""
批量测试5个模型的脚本
对 multhRGB78 测试集评估所有模型的分割性能：
  Precision, MIoU, MPA, Recall, AIT(平均推理时间)

用法: python run_test_all.py
      python run_test_all.py --models deeplabv3p_mobilenet hrnet_w18
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from tqdm import tqdm

from nets.segformer import SegFormer
from nets.unet import Unet
from nets.hrnet import HRnet
from nets.deeplabv3_plus import DeepLab
from utils.utils import cvtColor, preprocess_input, resize_image
from utils.utils_metrics import compute_mIoU


# 模型配置: model_name -> (权重路径, 显示名称)
MODEL_CONFIGS = {
    "deeplabv3p_mobilenet": {
        "display": "Ours (Improved DeepLabV3+)",
        "weight_dir": "logs/logs_multhRGB78_improved_deeplabv3p_mobilenet_256",
    },
    "deeplabv3p_xception": {
        "display": "DeepLabV3+ (Xception)",
        "weight_dir": "logs/logs_multhRGB78_deeplabv3p_xception_256/loss_2025_07_03_18_33_31",
    },
    "hrnet_w18": {
        "display": "HRNet",
        "weight_dir": "logs/logs_multhRGB78_hrnet_w18_256/loss_2025_07_05_02_05_11",
    },
    "unet_vgg": {
        "display": "UNet",
        "weight_dir": "logs/logs_multhRGB78_unet_vgg_256/loss_2025_07_05_08_37_09",
    },
    "segformer_b0": {
        "display": "Segformer",
        "weight_dir": "logs/logs_multhRGB78_segformer_b0_256/loss_2025_07_05_11_42_58",
    },
}


def create_model(model_name, num_classes):
    prefix = model_name.split("_")[0]
    variant = model_name.split("_")[1] if len(model_name.split("_")) > 1 else None
    if prefix == "segformer":
        return SegFormer(num_classes=num_classes, phi=variant, pretrained=False, rgbd=False)
    elif prefix == "deeplabv3p":
        return DeepLab(num_classes=num_classes, backbone=variant, downsample_factor=16, pretrained=False)
    elif prefix == "unet":
        return Unet(num_classes=num_classes, pretrained=False, backbone=variant)
    elif prefix == "hrnet":
        return HRnet(num_classes=num_classes, backbone=variant, pretrained=False)
    else:
        raise ValueError(f"不支持的模型: {model_name}")


def load_model(model_name, num_classes, weight_path, device):
    model = create_model(model_name, num_classes)
    print(f"  加载权重: {weight_path}")
    checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
    # 尝试直接加载
    try:
        model.load_state_dict(checkpoint, strict=False)
    except Exception:
        model_dict = model.state_dict()
        temp_dict = {k: v for k, v in checkpoint.items()
                     if k in model_dict and np.shape(model_dict[k]) == np.shape(v)}
        model_dict.update(temp_dict)
        model.load_state_dict(model_dict)
        print(f"  部分加载: {len(temp_dict)}/{len(model_dict)} 参数")
    if device.type == 'cuda':
        model = model.cuda()
    model.eval()
    return model


def predict_single(model, image, input_shape, cuda=True):
    """对单张图像进行预测，返回预测掩码"""
    image = cvtColor(image)
    original_h, original_w = np.array(image).shape[:2]
    image_data, nw, nh = resize_image(image, (input_shape[1], input_shape[0]))
    image_data = np.expand_dims(
        np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)), 0
    )
    with torch.no_grad():
        images = torch.from_numpy(image_data)
        if cuda:
            images = images.cuda()
        pr = model(images)
        if isinstance(pr, (list, tuple)):
            pr = pr[-1]
        pr = pr[0]
        pr = F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy()
        pr = pr[int((input_shape[0] - nh) // 2): int((input_shape[0] - nh) // 2 + nh),
                int((input_shape[1] - nw) // 2): int((input_shape[1] - nw) // 2 + nw)]
        pr = cv2.resize(pr, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
        pr = pr.argmax(axis=-1)
    return np.uint8(pr)


def evaluate_model(model_name, config, test_dir, test_lines, num_classes, name_classes, input_shape):
    """评估单个模型，返回指标字典"""
    print(f"\n{'='*60}")
    print(f"  评估模型: {config['display']} ({model_name})")
    print(f"{'='*60}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Cuda = device.type == 'cuda'
    print(f"  使用设备: {device}")

    # 查找权重文件
    weight_dir = config["weight_dir"]
    weight_path = None
    for wname in ["best_epoch_weights.pth", "last_epoch_weights.pth"]:
        p = os.path.join(weight_dir, wname)
        if os.path.exists(p):
            weight_path = p
            break
    if weight_path is None:
        print(f"  未找到权重文件: {weight_dir}")
        return None

    model = load_model(model_name, num_classes, weight_path, device)

    # 准备预测输出目录
    pred_dir = f"./temp_test_output/{model_name}/detection-results"
    os.makedirs(pred_dir, exist_ok=True)

    image_ids = [line.strip().split()[0] for line in test_lines if line.strip()]
    inference_times = []
    first = True

    print(f"  测试样本数: {len(image_ids)}")
    for image_id in tqdm(image_ids, desc=f"  {model_name}"):
        image_path = os.path.join(test_dir, "images", image_id + ".jpg")
        src_image = cv2.imread(image_path)
        if src_image is None:
            continue

        start_time = time.time()
        pred = predict_single(model, src_image, input_shape, cuda=Cuda)
        end_time = time.time()

        if not first:
            inference_times.append(end_time - start_time)
        else:
            first = False

        cv2.imwrite(os.path.join(pred_dir, image_id + ".png"), pred)

    # 计算指标
    gt_dir = os.path.join(test_dir, "masks")
    _, IoUs, PA_Recall, Precision, per_Accuracy = compute_mIoU(
        gt_dir, pred_dir, image_ids, num_classes, name_classes
    )

    miou = np.nanmean(IoUs) * 100
    mpa = np.nanmean(PA_Recall) * 100
    acc = per_Accuracy * 100
    avg_precision = np.nanmean(Precision) * 100
    avg_recall = np.nanmean(PA_Recall) * 100
    ait = np.mean(inference_times) * 1000 if inference_times else 0

    results = {
        "model": config["display"],
        "Precision(%)": round(avg_precision, 2),
        "MIoU(%)": round(miou, 2),
        "MPA(%)": round(mpa, 2),
        "Recall(%)": round(avg_recall, 2),
        "AIT(ms)": round(ait, 4),
        "Acc(%)": round(acc, 2),
        "IoUs": IoUs,
        "PA_Recall": PA_Recall,
        "Precision_per_class": Precision,
    }

    print(f"\n  {config['display']}:")
    print(f"    Precision={avg_precision:.2f}%, MIoU={miou:.2f}%, MPA={mpa:.2f}%, "
          f"Recall={avg_recall:.2f}%, AIT={ait:.4f}ms")
    for i in range(num_classes):
        print(f"    {name_classes[i]}: IoU={IoUs[i]*100:.2f}%, "
              f"Recall={PA_Recall[i]*100:.2f}%, Precision={Precision[i]*100:.2f}%")

    # 清理临时文件
    import shutil
    shutil.rmtree(f"./temp_test_output/{model_name}", ignore_errors=True)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='批量测试分割模型')
    parser.add_argument('--models', nargs='+', default=None, help='要测试的模型列表')
    parser.add_argument('--dataset', type=str, default='multhRGB78', help='数据集路径')
    args = parser.parse_args()

    num_classes = 2
    name_classes = ["Crop Rows", "Non-Crop Rows"]
    input_shape = [256, 256]
    test_dir = args.dataset

    # 读取测试集
    test_file = os.path.join(test_dir, "test.txt")
    with open(test_file, "r") as f:
        test_lines = f.readlines()
    print(f"测试集样本数: {len(test_lines)}")

    models_to_test = args.models if args.models else list(MODEL_CONFIGS.keys())

    all_results = []
    for model_name in models_to_test:
        if model_name not in MODEL_CONFIGS:
            print(f"未知模型: {model_name}, 跳过")
            continue
        config = MODEL_CONFIGS[model_name]
        result = evaluate_model(model_name, config, test_dir, test_lines,
                                num_classes, name_classes, input_shape)
        if result:
            all_results.append(result)

    # 打印对比表格
    print("\n" + "=" * 90)
    print("  模型分割性能对比")
    print("=" * 90)
    header = f"{'模型':<30s} {'Precision(%)':<14s} {'MIoU(%)':<10s} {'MPA(%)':<10s} {'Recall(%)':<12s} {'AIT(ms)':<10s}"
    print(header)
    print("-" * 90)
    for r in all_results:
        line = f"{r['model']:<30s} {r['Precision(%)']:<14.2f} {r['MIoU(%)']:<10.2f} {r['MPA(%)']:<10.2f} {r['Recall(%)']:<12.2f} {r['AIT(ms)']:<10.4f}"
        print(line)
    print("=" * 90)

    # 保存结果到文件
    result_file = "logs/test_comparison_results.txt"
    os.makedirs("logs", exist_ok=True)
    with open(result_file, "w", encoding="utf-8") as f:
        f.write("模型分割性能对比\n")
        f.write("=" * 90 + "\n")
        f.write(header + "\n")
        f.write("-" * 90 + "\n")
        for r in all_results:
            line = f"{r['model']:<30s} {r['Precision(%)']:<14.2f} {r['MIoU(%)']:<10.2f} {r['MPA(%)']:<10.2f} {r['Recall(%)']:<12.2f} {r['AIT(ms)']:<10.4f}"
            f.write(line + "\n")
        f.write("=" * 90 + "\n")
    print(f"\n结果已保存到: {result_file}")
