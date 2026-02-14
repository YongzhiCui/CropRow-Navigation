import os

import cv2
import numpy as np
import torch
from torch.utils.data.dataset import Dataset
from utils.utils import preprocess_input,  cvtColor, resize_image


class SegmentationDataset(Dataset):
    def __init__(self, annotation_lines, input_shape, num_classes, train, dataset_path):
        super(SegmentationDataset, self).__init__()
        self.annotation_lines   = annotation_lines
        self.length             = len(annotation_lines)
        self.input_shape        = input_shape
        self.num_classes        = num_classes
        self.train              = train
        self.dataset_path       = dataset_path

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        annotation_line = self.annotation_lines[index]
        name            = annotation_line.split()[0]

        #-------------------------------#
        #   从文件中读取图像
        #-------------------------------#
        jpg_path = os.path.join(os.path.join(self.dataset_path, "images"), name + ".jpg")
        mask_path = os.path.join(os.path.join(self.dataset_path, "masks"), name + ".png")
        depth_path = os.path.join(os.path.join(self.dataset_path, "depth"), name.replace("_color", "_depth") + ".jpg")

        # 使用OpenCV读取图像
        jpg = cv2.imread(jpg_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        #-------------------------------#
        #   数据增强
        #-------------------------------#
        jpg, mask    = self.get_random_data(jpg, mask, self.input_shape, random=self.train)
        jpg         = np.transpose(preprocess_input(np.array(jpg, np.float64)), [2, 0, 1])
        mask         = np.array(mask)

        mask[mask >= self.num_classes] = self.num_classes
        #-------------------------------------------------------#
        #   转化成one_hot的形式
        #   在这里需要+1是因为voc数据集有些标签具有白边部分
        #   我们需要将白边部分进行忽略，+1的目的是方便忽略。
        #-------------------------------------------------------#
        seg_labels = np.eye(self.num_classes + 1)[mask.reshape([-1])]
        seg_labels = seg_labels.reshape((int(self.input_shape[0]), int(self.input_shape[1]), self.num_classes + 1))


        return jpg, mask, seg_labels

    def rand(self, a=0, b=1):
        return np.random.rand() * (b - a) + a


    def get_random_data(self, image, label, input_shape, jitter=.3, hue=.1, sat=0.7, val=0.3, random=False):
        image = cvtColor(image)

        ih, iw = image.shape[:2]
        h, w = input_shape

        if not random:
            new_image, _, _ = resize_image(image, (w, h))
            new_label, _, _ = resize_image(label, (w, h), is_label=1)
            return new_image, new_label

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

        # Add gray borders to the resized image and label
        dx = int(self.rand(0, w-nw))
        dy = int(self.rand(0, h-nh))
        # 计算插入位置的起始点和结束点
        start_y, start_x = max(0, dy), max(0, dx)
        end_y, end_x = min(h, dy + nh), min(w, dx + nw)
        # 计算在新图像中插入的有效部分
        inserted_image = image[:end_y - start_y, :end_x - start_x, :]
        # 将有效部分插入到新图像中
        new_image = np.ones((h, w, 3), dtype=np.uint8) * 128
        new_image[start_y:end_y, start_x:end_x, :] = inserted_image

        # new_image[dy:dy + nh, dx:dx + nw, :] = image[:nh, :nw, :]
        inserted_label = label[:end_y - start_y, :end_x - start_x]
        new_label = np.zeros((h, w), dtype=np.uint8)
        new_label[start_y:end_y, start_x:end_x] = inserted_label

        image = new_image
        label = new_label

        #------------------------------------------#
        #   翻转图像
        #------------------------------------------#

        flip = self.rand()<.5
        if flip:
            image = cv2.flip(image, 1)
            label = cv2.flip(label, 1)

        #------------------------------------------#
        #   高斯模糊
        #------------------------------------------#

        blur = self.rand() < 0.25
        if blur:
            image = cv2.GaussianBlur(image, (5, 5), 0)

        #------------------------------------------#
        #   旋转
        #------------------------------------------#
        rotate = self.rand() < 0.25
        if rotate: 
            center      = (w // 2, h // 2)
            rotation    = np.random.randint(-10, 11)
            M           = cv2.getRotationMatrix2D(center, -rotation, scale=1)
            image  = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(128, 128, 128))
            label       = cv2.warpAffine(np.array(label, np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=(0))

        #---------------------------------#
        #   对图像进行色域变换
        #   计算色域变换的参数
        #---------------------------------#
        r               = np.random.uniform(-1, 1, 3) * [hue, sat, val] + 1
        #---------------------------------#
        #   将图像转到HSV上
        #---------------------------------#
        hue, sat, val   = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
        dtype           = image.dtype
        #---------------------------------#
        #   应用变换
        #---------------------------------#
        x       = np.arange(0, 256, dtype=r.dtype)
        lut_hue = ((x * r[0]) % 180).astype(dtype)
        lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
        lut_val = np.clip(x * r[2], 0, 255).astype(dtype)

        image = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
        image = cv2.cvtColor(image, cv2.COLOR_HSV2RGB)

        # # 标签可视化
        # color_map = {
        # 1: [255, 0, 0],
        # 2: [0, 255, 0],
        # 3: [0, 0, 255],
        # 4: [200, 0, 255]
        # }
        # color_mask = np.zeros((h, w, 3), dtype=np.uint8)
        # for class_idx, color in color_map.items():
        #     color_mask[label == class_idx] = color
        # # 将原图和彩色掩码融合
        # alpha = 0.7  # 调整透明度，0表示完全透明，1表示完全不透明
        # overlay = cv2.addWeighted(image, 1 - alpha, color_mask, alpha, 0)
        # cv2.imshow("img", overlay)
        # cv2.waitKey(0)

        return image, label


def seg_dataset_collate(batch):
    images      = []
    masks        = []
    seg_labels  = []
    for img, mask, labels in batch:
        images.append(img)
        masks.append(mask)
        seg_labels.append(labels)
    images      = torch.from_numpy(np.array(images)).type(torch.FloatTensor)
    masks        = torch.from_numpy(np.array(masks)).long()
    seg_labels  = torch.from_numpy(np.array(seg_labels)).type(torch.FloatTensor)
    return images, masks, seg_labels
