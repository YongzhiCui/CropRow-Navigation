"""
Offline data augmentation: 5 augmentations + original = 6x.
1) Brightness & Contrast  2) Horizontal+Vertical flip  3) Blur  4) Noise  5) Rotation
Then split 8:1:1 into train/val/test txt files.
"""
import os
import cv2
import numpy as np
import random
import shutil

random.seed(42)
np.random.seed(42)

img_dir = os.path.join('multhRGB78', 'images')
mask_dir = os.path.join('multhRGB78', 'masks')

tmp_img = os.path.join('multhRGB78', '_tmp_images')
tmp_mask = os.path.join('multhRGB78', '_tmp_masks')
os.makedirs(tmp_img, exist_ok=True)
os.makedirs(tmp_mask, exist_ok=True)

num_orig = len([f for f in os.listdir(img_dir) if f.endswith('.jpg')])
print(f"Original images: {num_orig}")
print(f"Expected total: {num_orig * 6}")

counter = 0
for idx in range(num_orig):
    img = cv2.imread(os.path.join(img_dir, f'{idx}.jpg'))
    mask = cv2.imread(os.path.join(mask_dir, f'{idx}.png'), cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        print(f"Warning: skipping {idx}")
        continue
    h, w = img.shape[:2]

    # 0) Original
    cv2.imwrite(os.path.join(tmp_img, f'{counter}.jpg'), img)
    cv2.imwrite(os.path.join(tmp_mask, f'{counter}.png'), mask)
    counter += 1

    # 1) Brightness & Contrast
    alpha = np.random.uniform(0.7, 1.3)
    beta = np.random.randint(-30, 31)
    img_bc = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    cv2.imwrite(os.path.join(tmp_img, f'{counter}.jpg'), img_bc)
    cv2.imwrite(os.path.join(tmp_mask, f'{counter}.png'), mask)
    counter += 1

    # 2) Horizontal flip + Vertical flip (one augmentation)
    img_hvf = cv2.flip(img, -1)   # -1 = both horizontal and vertical
    mask_hvf = cv2.flip(mask, -1)
    cv2.imwrite(os.path.join(tmp_img, f'{counter}.jpg'), img_hvf)
    cv2.imwrite(os.path.join(tmp_mask, f'{counter}.png'), mask_hvf)
    counter += 1

    # 3) Gaussian blur
    ksize = random.choice([3, 5, 7])
    img_blur = cv2.GaussianBlur(img, (ksize, ksize), 0)
    cv2.imwrite(os.path.join(tmp_img, f'{counter}.jpg'), img_blur)
    cv2.imwrite(os.path.join(tmp_mask, f'{counter}.png'), mask)
    counter += 1

    # 4) Gaussian noise
    noise = np.random.normal(0, 15, img.shape).astype(np.float32)
    img_noise = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(tmp_img, f'{counter}.jpg'), img_noise)
    cv2.imwrite(os.path.join(tmp_mask, f'{counter}.png'), mask)
    counter += 1

    # 5) Random rotation (+-15 degrees)
    angle = np.random.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img_rot = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    mask_rot = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    cv2.imwrite(os.path.join(tmp_img, f'{counter}.jpg'), img_rot)
    cv2.imwrite(os.path.join(tmp_mask, f'{counter}.png'), mask_rot)
    counter += 1

    if (idx + 1) % 100 == 0:
        print(f"  Processed {idx+1}/{num_orig}, total: {counter}")

print(f"\nAugmentation done! Total: {counter}")

# Replace original dirs with augmented
print("\nReplacing original dirs...")
shutil.rmtree(img_dir)
shutil.rmtree(mask_dir)
os.rename(tmp_img, img_dir)
os.rename(tmp_mask, mask_dir)

# Split 8:1:1
indices = list(range(counter))
random.shuffle(indices)
n_train = int(counter * 0.8)
n_val = int(counter * 0.1)

train_ids = sorted(indices[:n_train])
val_ids = sorted(indices[n_train:n_train + n_val])
test_ids = sorted(indices[n_train + n_val:])

out_dir = 'multhRGB78'
for name, ids in [('train.txt', train_ids), ('val.txt', val_ids), ('test.txt', test_ids)]:
    with open(os.path.join(out_dir, name), 'w') as f:
        for i in ids:
            f.write(f'{i}\n')

print(f"Split: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
print("Done!")
