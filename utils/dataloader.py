import os
import cv2
import numpy as np
import torch
from torch.utils.data.dataset import Dataset
from utils.utils import preprocess_input, preprocess_depth, preprocess_depth_npy, cvtColor, resize_image


class SegmentationDataset(Dataset):
    def __init__(self, annotation_lines, input_shape, num_classes, train, dataset_path, rgbd, dual):
        super(SegmentationDataset, self).__init__()
        # 过滤掉空行
        self.annotation_lines = [line.strip() for line in annotation_lines if line.strip()]
        self.length = len(self.annotation_lines)
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.train = train
        self.dataset_path = dataset_path
        self.rgbd = rgbd
        self.npy = True
        self.dual = dual


    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if index >= self.length or self.length == 0:
            raise IndexError(f"索引 {index} 超出范围，数据集为空或索引无效。")

        annotation_line = self.annotation_lines[index].strip()  # 去除前后空白字符

        if not annotation_line:  # 跳过空行
            print(f"Warning: Empty annotation line at index {index}, skipping...")
            return self.__getitem__((index + 1) % self.length)  # 取下一个样本

        parts = annotation_line.split()
        if len(parts) == 0:  # 防止 split 为空
            print(f"Warning: Malformed annotation at index {index}: {annotation_line}")
            return self.__getitem__((index + 1) % self.length)

        name = parts[0]  # 继续执行

        # Handle RGBD input
        if self.rgbd:
            img_path = os.path.join(self.dataset_path, "images", name + ".jpg")
            mask_path = os.path.join(self.dataset_path, "masks", name + ".png")
            depth_npy_path = os.path.join(self.dataset_path, "depth_npy", name.replace("_color", "_depth") + ".npy")
            depth_path = os.path.join(self.dataset_path, "depth", name.replace("_color", "_depth") + ".jpg")

            # Load image, mask, and depth
            img = cv2.imread(img_path)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            depth = np.load(depth_npy_path) if self.npy else cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)

            if img is None or mask is None or depth is None:
                raise FileNotFoundError(f"文件缺失: {img_path}, {mask_path}, 或 {depth_path}")

            # Data augmentation
            img, depth, mask = self.get_random_data_rgbd(img, depth, mask, self.input_shape, random=self.train)

            img = preprocess_input(np.array(img, np.float64))
            depth = preprocess_depth_npy(depth) if self.npy else preprocess_depth(depth)

            mask = np.array(mask)
            mask[mask >= self.num_classes] = self.num_classes

            seg_labels = np.eye(self.num_classes + 1)[mask.reshape([-1])]
            seg_labels = seg_labels.reshape((self.input_shape[0], self.input_shape[1], self.num_classes + 1))

            if self.dual:
                img = np.transpose(img, [2, 0, 1])
                depth = np.expand_dims(depth, axis=-1)
                depth = np.transpose(depth, [2, 0, 1])
                return img, mask, seg_labels, depth
            else:
                img_rgbd = np.dstack((img, depth))
                img_rgbd = np.transpose(img_rgbd, [2, 0, 1])
                return img_rgbd, mask, seg_labels

        # Handle RGB input
        else:
            img_path = os.path.join(self.dataset_path, "images", name + ".jpg")
            mask_path = os.path.join(self.dataset_path, "masks", name + ".png")

            img = cv2.imread(img_path)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            if img is None or mask is None:
                raise FileNotFoundError(f"文件缺失: {img_path} 或 {mask_path}")

            img, mask = self.get_random_data(img, mask, self.input_shape, random=self.train)

            img = np.transpose(preprocess_input(np.array(img, np.float64)), [2, 0, 1])
            mask = np.array(mask)
            mask[mask >= self.num_classes] = self.num_classes

            seg_labels = np.eye(self.num_classes + 1)[mask.reshape([-1])]
            seg_labels = seg_labels.reshape((self.input_shape[0], self.input_shape[1], self.num_classes + 1))
            return img, mask, seg_labels

    def rand(self, a=0, b=1):
        return np.random.rand() * (b - a) + a

    def get_random_data(self, image, label, input_shape, jitter=.3, hue=.1, sat=0.7, val=0.3, random=False):
        ih, iw = image.shape[:2]
        h, w = input_shape

        if not random:
            image, _, _ = resize_image(image, (w, h))
            label, _, _ = resize_image(label, (w, h), is_label=1)
            return image, label

        # Resize and crop
        new_ar = iw / ih * self.rand(1 - jitter, 1 + jitter) / self.rand(1 - jitter, 1 + jitter)
        scale = self.rand(0.5, 2)
        if new_ar < 1:
            nh = int(scale * h)
            nw = int(nh * new_ar)
        else:
            nw = int(scale * w)
            nh = int(nw / new_ar)

        # Resize image and label
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_CUBIC)
        label = cv2.resize(label, (nw, nh), interpolation=cv2.INTER_NEAREST)

        # Compute padding
        dx = max(0, min(w - nw, int(self.rand(0, w - nw))))
        dy = max(0, min(h - nh, int(self.rand(0, h - nh))))

        # Allocate space for the new image and label
        new_image = np.ones((h, w, 3), dtype=np.uint8) * 128
        new_label = np.zeros((h, w), dtype=np.uint8)

        new_image[dy:dy + nh, dx:dx + nw, :] = image[:min(nh, h - dy), :min(nw, w - dx), :]
        new_label[dy:dy + nh, dx:dx + nw] = label[:min(nh, h - dy), :min(nw, w - dx)]

        # Random flip
        if self.rand() < 0.5:
            new_image = cv2.flip(new_image, 1)
            new_label = cv2.flip(new_label, 1)

        return new_image, new_label


def seg_dataset_collate(batch):
    images, masks, seg_labels, depths = [], [], [], []
    for item in batch:
        if len(item) == 4:  # RGBD
            img, mask, seg_label, depth = item
            images.append(img)
            masks.append(mask)
            seg_labels.append(seg_label)
            depths.append(depth)
        else:  # RGB
            img, mask, seg_label = item
            images.append(img)
            masks.append(mask)
            seg_labels.append(seg_label)

    images = torch.from_numpy(np.array(images)).float()
    masks = torch.from_numpy(np.array(masks)).long()
    seg_labels = torch.from_numpy(np.array(seg_labels)).float()

    if depths:
        depths = torch.from_numpy(np.array(depths)).float()
        return images, masks, seg_labels, depths
    else:
        return images, masks, seg_labels
