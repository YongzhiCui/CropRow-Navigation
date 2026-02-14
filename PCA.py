import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from skimage.measure import label, regionprops
import random
import math


# 尝试使用SimHei字体
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体
    plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
except:
    print("警告: 无法加载SimHei字体，标题可能无法正确显示中文")


class RANSACCropRowNavigationExtractor:
    def __init__(self):
        self.debug_mode = True

    def extract_navigation_with_ransac(self, image_path, num_center_rows=1, visualize_steps=True):
        """
        使用RANSAC算法提取中间作物行的鲁棒导航线

        参数:
        image_path: 图像路径
        num_center_rows: 中间作物行数量
        visualize_steps: 是否显示处理步骤
        """

        # 1. 读取图像和预处理
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image_rgb.shape[:2]

        print(f"图像尺寸: {width} x {height}")

        # 2. 提取作物行掩码
        mask = self._extract_crop_mask(image_rgb)

        # 3. 检测和排序所有作物行
        all_crop_rows = self._detect_and_sort_crop_rows(mask)
        print(f"检测到 {len(all_crop_rows)} 个作物行")

        # 4. 选择中间的作物行
        selected_crop_rows = self._select_center_rows(all_crop_rows, num_center_rows)
        print(f"选择了 {len(selected_crop_rows)} 个中间作物行")

        # 5. 创建选定作物行的掩码
        selected_mask = self._create_selected_mask(mask, selected_crop_rows)

        # 6. 使用RANSAC为每个选定作物行提取导航线
        navigation_lines = []
        ransac_results = []

        for i, crop_row in enumerate(selected_crop_rows):
            print(f"\n处理作物行 {i + 1}/{len(selected_crop_rows)}...")

            # 获取当前作物行的像素点
            crop_points = self._get_crop_row_points(mask, crop_row['label'])

            if len(crop_points) < 10:
                print(f"  作物行 {i + 1} 像素点太少，跳过")
                continue

            # 使用RANSAC拟合直线
            best_line, best_inliers, ransac_info = self._fit_line_with_ransac(
                crop_points,
                iterations=1000,
                threshold=3.0,
                min_inliers_ratio=0.6
            )

            if best_line is not None:
                # 扩展导航线到图像边界
                extended_line = self._extend_line_to_image_boundary(best_line, width, height)
                navigation_lines.append(extended_line)
                ransac_results.append(ransac_info)

                print(f"  作物行 {i + 1} RANSAC结果:")
                print(
                    f"    内点数量: {len(best_inliers)}/{len(crop_points)} ({len(best_inliers) / len(crop_points) * 100:.1f}%)")
                print(f"    迭代次数: {ransac_info['iterations']}")
                print(f"    拟合误差: {ransac_info['error']:.2f}")
            else:
                print(f"  作物行 {i + 1} RANSAC拟合失败")

        # 7. 可视化结果
        if visualize_steps:
            self._visualize_ransac_results(
                image_rgb, mask, selected_mask, all_crop_rows,
                selected_crop_rows, navigation_lines, ransac_results
            )

        return navigation_lines, selected_mask, all_crop_rows, selected_crop_rows, ransac_results

    def _extract_crop_mask(self, image_rgb):
        """
        提取作物行掩码
        """
        # 提取蓝色区域
        lower_blue = np.array([0, 0, 100])
        upper_blue = np.array([100, 100, 255])
        mask = cv2.inRange(image_rgb, lower_blue, upper_blue)

        # 形态学操作优化掩码
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        return mask

    def _detect_and_sort_crop_rows(self, mask, min_area=200):
        """
        检测和排序所有作物行
        """
        # 连通组件分析
        labeled_mask = label(mask)
        regions = regionprops(labeled_mask)

        # 过滤和收集作物行信息
        crop_rows = []
        for i, region in enumerate(regions):
            if region.area >= min_area:
                crop_rows.append({
                    'id': i + 1,
                    'label': region.label,
                    'area': region.area,
                    'centroid': region.centroid,  # (y, x)
                    'bbox': region.bbox,
                    'region': region
                })

        # 按垂直位置排序（从上到下）
        crop_rows.sort(key=lambda x: x['centroid'][0])

        return crop_rows

    def _select_center_rows(self, crop_rows, num_center_rows):
        """
        选择中间的作物行
        """
        if len(crop_rows) == 0:
            return []

        total_rows = len(crop_rows)
        center_idx = total_rows // 2

        if num_center_rows == 1:
            selected_rows = [crop_rows[center_idx]]
        else:  # num_center_rows == 2
            if total_rows >= 2:
                if total_rows % 2 == 0:
                    # 偶数行，选择中间两行
                    selected_rows = [crop_rows[center_idx - 1], crop_rows[center_idx]]
                else:
                    # 奇数行，选择中间行和相邻行
                    if center_idx < total_rows - 1:
                        selected_rows = [crop_rows[center_idx], crop_rows[center_idx + 1]]
                    else:
                        selected_rows = [crop_rows[center_idx - 1], crop_rows[center_idx]]
            else:
                selected_rows = crop_rows

        return selected_rows

    def _create_selected_mask(self, original_mask, selected_crop_rows):
        """
        创建只包含选定作物行的掩码
        """
        labeled_mask = label(original_mask)
        selected_mask = np.zeros_like(original_mask)

        for crop_row in selected_crop_rows:
            region_mask = (labeled_mask == crop_row['label'])
            selected_mask[region_mask] = 255

        return selected_mask

    def _get_crop_row_points(self, mask, label_id):
        """
        获取指定作物行的像素点
        """
        labeled_mask = label(mask)
        region_mask = (labeled_mask == label_id)

        # 获取像素点坐标
        crop_pixels = np.where(region_mask)
        points = np.column_stack((crop_pixels[1], crop_pixels[0]))  # (x, y)

        return points

    def _fit_line_with_ransac(self, points, iterations=1000, threshold=3.0, min_inliers_ratio=0.5):
        """
        使用RANSAC算法拟合直线

        参数:
        points: 输入点集 [(x, y), ...]
        iterations: 最大迭代次数
        threshold: 内点距离阈值
        min_inliers_ratio: 最小内点比例

        返回:
        best_line: 最佳直线参数 [a, b, c] (ax + by + c = 0)
        best_inliers: 最佳内点集合
        ransac_info: RANSAC算法信息
        """

        if len(points) < 2:
            return None, None, None

        best_line = None
        best_inliers = []
        best_score = 0
        actual_iterations = 0

        min_inliers = max(2, int(len(points) * min_inliers_ratio))

        for iteration in range(iterations):
            actual_iterations += 1

            # 1. 随机选择2个点
            if len(points) < 2:
                break

            sample_indices = random.sample(range(len(points)), 2)
            p1 = points[sample_indices[0]]
            p2 = points[sample_indices[1]]

            # 2. 计算直线参数 ax + by + c = 0
            line_params = self._calculate_line_parameters(p1, p2)
            if line_params is None:
                continue

            a, b, c = line_params

            # 3. 计算所有点到直线的距离，统计内点
            inliers = []
            for i, point in enumerate(points):
                distance = abs(a * point[0] + b * point[1] + c) / np.sqrt(a * a + b * b)
                if distance <= threshold:
                    inliers.append(i)

            # 4. 评估当前模型
            if len(inliers) > len(best_inliers) and len(inliers) >= min_inliers:
                best_line = [a, b, c]
                best_inliers = inliers.copy()
                best_score = len(inliers)

        # 5. 使用所有内点重新拟合直线（最小二乘优化）
        if len(best_inliers) >= 2:
            inlier_points = points[best_inliers]
            refined_line = self._refine_line_with_least_squares(inlier_points)
            if refined_line is not None:
                best_line = refined_line

        # 6. 计算最终误差
        final_error = 0
        if best_line is not None and len(best_inliers) > 0:
            a, b, c = best_line
            inlier_points = points[best_inliers]
            distances = [abs(a * p[0] + b * p[1] + c) / np.sqrt(a * a + b * b) for p in inlier_points]
            final_error = np.mean(distances)

        ransac_info = {
            'iterations': actual_iterations,
            'inliers_count': len(best_inliers),
            'inliers_ratio': len(best_inliers) / len(points) if len(points) > 0 else 0,
            'error': final_error,
            'threshold': threshold
        }

        return best_line, best_inliers, ransac_info

    def _calculate_line_parameters(self, p1, p2):
        """
        根据两个点计算直线参数 ax + by + c = 0
        """
        x1, y1 = p1
        x2, y2 = p2

        # 检查两点是否重合
        if abs(x2 - x1) < 1e-6 and abs(y2 - y1) < 1e-6:
            return None

        # 计算直线参数
        a = y2 - y1
        b = x1 - x2
        c = x2 * y1 - x1 * y2

        # 归一化
        norm = np.sqrt(a * a + b * b)
        if norm > 0:
            a /= norm
            b /= norm
            c /= norm

        return [a, b, c]

    def _refine_line_with_least_squares(self, points):
        """
        使用最小二乘法优化直线拟合
        """
        if len(points) < 2:
            return None

        # 使用OpenCV的fitLine函数
        points_cv = points.astype(np.float32).reshape(-1, 1, 2)
        line = cv2.fitLine(points_cv, cv2.DIST_L2, 0, 0.01, 0.01)

        # 转换为 ax + by + c = 0 形式
        vx, vy, x0, y0 = line.flatten()

        # 方向向量 (vx, vy)，点 (x0, y0)
        # 直线方程: vy * (x - x0) - vx * (y - y0) = 0
        # 即: vy * x - vx * y + (vx * y0 - vy * x0) = 0
        a = vy
        b = -vx
        c = vx * y0 - vy * x0

        # 归一化
        norm = np.sqrt(a * a + b * b)
        if norm > 0:
            a /= norm
            b /= norm
            c /= norm

        return [a, b, c]

    def _extend_line_to_image_boundary(self, line_params, width, height):
        """
        将直线扩展到图像边界
        """
        a, b, c = line_params

        # 计算与图像边界的交点
        intersections = []

        # 与左边界 x=0 的交点
        if abs(b) > 1e-6:
            y = -c / b
            if 0 <= y <= height - 1:
                intersections.append([0, y])

        # 与右边界 x=width-1 的交点
        if abs(b) > 1e-6:
            y = -(a * (width - 1) + c) / b
            if 0 <= y <= height - 1:
                intersections.append([width - 1, y])

        # 与上边界 y=0 的交点
        if abs(a) > 1e-6:
            x = -c / a
            if 0 <= x <= width - 1:
                intersections.append([x, 0])

        # 与下边界 y=height-1 的交点
        if abs(a) > 1e-6:
            x = -(b * (height - 1) + c) / a
            if 0 <= x <= width - 1:
                intersections.append([x, height - 1])

        # 选择两个最远的交点
        if len(intersections) >= 2:
            intersections = np.array(intersections)
            # 去除重复点
            unique_intersections = []
            for intersection in intersections:
                is_duplicate = False
                for existing in unique_intersections:
                    if np.linalg.norm(intersection - existing) < 1.0:
                        is_duplicate = True
                        break
                if not is_duplicate:
                    unique_intersections.append(intersection)

            if len(unique_intersections) >= 2:
                # 选择距离最远的两个点
                max_dist = 0
                best_pair = None
                for i in range(len(unique_intersections)):
                    for j in range(i + 1, len(unique_intersections)):
                        dist = np.linalg.norm(unique_intersections[i] - unique_intersections[j])
                        if dist > max_dist:
                            max_dist = dist
                            best_pair = [unique_intersections[i], unique_intersections[j]]

                return best_pair

        return None

    def _visualize_ransac_results(self, image, mask, selected_mask, all_crop_rows,
                                  selected_crop_rows, navigation_lines, ransac_results):
        """
        可视化RANSAC结果
        """
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))

        # 第一行
        # 原图
        axes[0, 0].imshow(image)
        axes[0, 0].set_title('原始图像', fontsize=14)
        axes[0, 0].axis('off')

        # 全部作物行掩码
        axes[0, 1].imshow(mask, cmap='gray')
        axes[0, 1].set_title(f'全部作物行掩码 ({len(all_crop_rows)}行)', fontsize=14)
        axes[0, 1].axis('off')

        # 选定的作物行掩码
        axes[0, 2].imshow(selected_mask, cmap='gray')
        axes[0, 2].set_title(f'选定作物行掩码 ({len(selected_crop_rows)}行)', fontsize=14)
        axes[0, 2].axis('off')

        # 第二行
        # 标记所有作物行
        axes[1, 0].imshow(image)
        for i, crop_row in enumerate(all_crop_rows):
            centroid = crop_row['centroid']
            axes[1, 0].plot(centroid[1], centroid[0], 'ro', markersize=10)
            axes[1, 0].text(centroid[1], centroid[0], f'{crop_row["id"]}',
                            color='white', fontsize=12, ha='center', va='center', weight='bold')
        axes[1, 0].set_title('所有作物行编号', fontsize=14)
        axes[1, 0].axis('off')

        # 标记选定的作物行
        axes[1, 1].imshow(image)
        for i, crop_row in enumerate(selected_crop_rows):
            centroid = crop_row['centroid']
            axes[1, 1].plot(centroid[1], centroid[0], 'go', markersize=15)
            axes[1, 1].text(centroid[1], centroid[0], f'选定{i + 1}',
                            color='white', fontsize=12, ha='center', va='center', weight='bold')
        axes[1, 1].set_title('选定的中间作物行', fontsize=14)
        axes[1, 1].axis('off')

        # RANSAC导航线结果
        axes[1, 2].imshow(image)

        # 显示选定作物行的轮廓
        contours, _ = cv2.findContours(selected_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            contour_squeezed = np.squeeze(contour)
            if len(contour_squeezed.shape) == 2:
                axes[1, 2].plot(contour_squeezed[:, 0], contour_squeezed[:, 1], 'y-', linewidth=2, alpha=0.7)

        # 绘制RANSAC导航线
        colors = ['red', 'green', 'blue', 'purple', 'orange']
        for i, line in enumerate(navigation_lines):
            color = colors[i % len(colors)]
            start_point, end_point = line

            # 绘制导航线
            axes[1, 2].plot([start_point[0], end_point[0]],
                            [start_point[1], end_point[1]],
                            color=color, linewidth=5, label=f'RANSAC导航线{i + 1}')

            # 标记起点和终点
            axes[1, 2].plot(start_point[0], start_point[1], 'o', color=color, markersize=10)
            axes[1, 2].plot(end_point[0], end_point[1], 's', color=color, markersize=10)

            # 标记中心点
            center_x = (start_point[0] + end_point[0]) / 2
            center_y = (start_point[1] + end_point[1]) / 2
            axes[1, 2].plot(center_x, center_y, '+', color=color, markersize=15, markeredgewidth=4)

            # 添加RANSAC信息
            if i < len(ransac_results):
                info = ransac_results[i]
                info_text = f"内点率: {info['inliers_ratio'] * 100:.1f}%\n误差: {info['error']:.2f}"
                axes[1, 2].text(center_x + 20, center_y, info_text,
                                color=color, fontsize=10, weight='bold',
                                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        axes[1, 2].set_title('RANSAC鲁棒导航线', fontsize=14)
        axes[1, 2].legend()
        axes[1, 2].axis('off')

        plt.tight_layout()
        plt.show()


def compare_pca_vs_ransac(image_path, num_center_rows=1):
    """
    比较PCA和RANSAC方法的导航线提取效果
    """
    # RANSAC方法
    ransac_extractor = RANSACCropRowNavigationExtractor()
    ransac_lines, ransac_mask, all_rows, selected_rows, ransac_info = ransac_extractor.extract_navigation_with_ransac(
        image_path, num_center_rows=num_center_rows, visualize_steps=False
    )

    # 简单PCA方法（作为对比）
    pca_lines = []
    for crop_row in selected_rows:
        mask = ransac_extractor._extract_crop_mask(cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB))
        points = ransac_extractor._get_crop_row_points(mask, crop_row['label'])

        if len(points) >= 2:
            # 简单PCA拟合
            center = np.mean(points, axis=0)
            cov_matrix = np.cov(points.T)
            eigenvals, eigenvecs = np.linalg.eig(cov_matrix)
            main_direction = eigenvecs[:, np.argmax(eigenvals)]

            # 生成PCA导航线
            length = 500  # 固定长度
            start_point = center - main_direction * length
            end_point = center + main_direction * length
            pca_lines.append([start_point, end_point])

    # 可视化比较
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))

    image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)

    # 原图
    axes[0].imshow(image)
    axes[0].set_title('原始图像', fontsize=14)
    axes[0].axis('off')

    # PCA结果
    axes[1].imshow(image)
    for i, line in enumerate(pca_lines):
        start_point, end_point = line
        axes[1].plot([start_point[0], end_point[0]],
                     [start_point[1], end_point[1]],
                     'b-', linewidth=4, label=f'PCA导航线{i + 1}')
    axes[1].set_title('传统PCA方法', fontsize=14)
    axes[1].legend()
    axes[1].axis('off')

    # RANSAC结果
    axes[2].imshow(image)
    for i, line in enumerate(ransac_lines):
        start_point, end_point = line
        axes[2].plot([start_point[0], end_point[0]],
                     [start_point[1], end_point[1]],
                     'r-', linewidth=4, label=f'RANSAC导航线{i + 1}')

        # 添加RANSAC质量信息
        if i < len(ransac_info):
            info = ransac_info[i]
            center_x = (start_point[0] + end_point[0]) / 2
            center_y = (start_point[1] + end_point[1]) / 2
            info_text = f"内点率: {info['inliers_ratio'] * 100:.1f}%"
            axes[2].text(center_x, center_y - 30, info_text,
                         color='red', fontsize=12, weight='bold', ha='center',
                         bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

    axes[2].set_title('RANSAC鲁棒方法', fontsize=14)
    axes[2].legend()
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()

    return ransac_lines, pca_lines, ransac_info


def main_ransac_navigation():
    """
    RANSAC导航线提取主函数
    """
    # 图像路径
    image_path = r"D:\Small Paper\FengeYanMa\5.png"

    extractor = RANSACCropRowNavigationExtractor()

    print("=" * 60)
    print("基于RANSAC的鲁棒作物行导航线提取")
    print("=" * 60)

    try:
        # 提取中间1行作物行的RANSAC导航线
        print("\n提取中间1行作物行的RANSAC导航线...")
        nav_lines1, selected_mask1, all_rows1, selected_rows1, ransac_info1 = extractor.extract_navigation_with_ransac(
            image_path, num_center_rows=1, visualize_steps=True
        )

        print("\n" + "=" * 40)
        print("RANSAC算法详细结果:")
        print("=" * 40)

        for i, info in enumerate(ransac_info1):
            print(f"作物行 {i + 1} RANSAC统计:")
            print(f"  迭代次数: {info['iterations']}")
            print(f"  内点数量: {info['inliers_count']}")
            print(f"  内点比例: {info['inliers_ratio'] * 100:.1f}%")
            print(f"  平均误差: {info['error']:.2f} 像素")
            print(f"  距离阈值: {info['threshold']:.1f} 像素")

        # 比较PCA和RANSAC方法
        print("\n" + "=" * 40)
        print("PCA vs RANSAC 方法比较:")
        print("=" * 40)

        ransac_lines, pca_lines, ransac_detailed = compare_pca_vs_ransac(image_path, num_center_rows=1)

        print(f"PCA方法提取的导航线数量: {len(pca_lines)}")
        print(f"RANSAC方法提取的导航线数量: {len(ransac_lines)}")

        return nav_lines1, selected_mask1, all_rows1, selected_rows1, ransac_info1

    except Exception as e:
        print(f"处理过程中出现错误: {str(e)}")
        return None, None, None, None, None


# 简化使用函数
def extract_robust_navigation_lines(image_path, num_center_rows=1, ransac_threshold=3.0, min_inliers_ratio=0.6):
    """
    简化的RANSAC鲁棒导航线提取函数

    参数:
    image_path: 图像路径
    num_center_rows: 中间作物行数量
    ransac_threshold: RANSAC距离阈值
    min_inliers_ratio: 最小内点比例

    返回:
    navigation_lines: 导航线列表
    selected_mask: 选定作物行掩码
    ransac_info: RANSAC算法详细信息
    """
    extractor = RANSACCropRowNavigationExtractor()

    # 修改RANSAC参数
    nav_lines, selected_mask, all_rows, selected_rows, ransac_info = extractor.extract_navigation_with_ransac(
        image_path, num_center_rows=num_center_rows, visualize_steps=True
    )

    return nav_lines, selected_mask, ransac_info


if __name__ == "__main__":
    # 使用RANSAC方法
    nav_lines, mask, all_rows, selected_rows, ransac_info = main_ransac_navigation()

    # 或者使用简化版本
    # nav_lines, selected_mask, ransac_info = extract_robust_navigation_lines(
    #     "your_image_path.png",
    #     num_center_rows=1,
    #     ransac_threshold=3.0,
    #     min_inliers_ratio=0.6
    # )
