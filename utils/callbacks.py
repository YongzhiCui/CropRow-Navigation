import os
import time

import matplotlib
import torch
import torch.nn.functional as F

matplotlib.use('Agg')
from matplotlib import pyplot as plt
import scipy.signal

import cv2
import shutil
import numpy as np

# from PIL import Image
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from .utils import cvtColor, preprocess_input, preprocess_depth, preprocess_depth_npy, resize_image
from .utils_metrics import compute_mIoU


class LossHistory():
    def __init__(self, log_dir, model, input_shape):
        self.log_dir    = log_dir
        self.losses     = []
        self.val_loss   = []
        
        os.makedirs(self.log_dir)
        self.writer     = SummaryWriter(self.log_dir)
        try:
            dummy_input     = torch.randn(2, 3, input_shape[0], input_shape[1])
            self.writer.add_graph(model, dummy_input)
        except:
            pass

    def append_loss(self, epoch, loss, val_loss):
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

        self.losses.append(loss)
        self.val_loss.append(val_loss)

        with open(os.path.join(self.log_dir, "epoch_loss.txt"), 'a') as f:
            f.write(str(loss))
            f.write("\n")
        with open(os.path.join(self.log_dir, "epoch_val_loss.txt"), 'a') as f:
            f.write(str(val_loss))
            f.write("\n")

        self.writer.add_scalar('loss', loss, epoch)
        self.writer.add_scalar('val_loss', val_loss, epoch)
        self.loss_plot()

    def loss_plot(self):
        iters = range(len(self.losses))

        plt.figure()
        plt.plot(iters, self.losses, 'red', linewidth = 2, label='train loss')
        plt.plot(iters, self.val_loss, 'coral', linewidth = 2, label='val loss')
        try:
            if len(self.losses) < 25:
                num = 5
            else:
                num = 15
            
            plt.plot(iters, scipy.signal.savgol_filter(self.losses, num, 3), 'green', linestyle = '--', linewidth = 2, label='smooth train loss')
            plt.plot(iters, scipy.signal.savgol_filter(self.val_loss, num, 3), '#8B4513', linestyle = '--', linewidth = 2, label='smooth val loss')
        except:
            pass

        plt.grid(True)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend(loc="upper right")

        plt.savefig(os.path.join(self.log_dir, "epoch_curve_loss.png"))

        plt.cla()
        plt.close("all")

class EvalCallback():
    def __init__(self, net, input_shape, num_classes, name_classes, image_ids, dataset_path, log_dir, cuda, \
            miou_out_path="./temp_miou_out", eval_flag=True, period=1, rgbd = False):
        super(EvalCallback, self).__init__()
        
        self.net                = net
        self.input_shape        = input_shape
        self.num_classes        = num_classes
        self.name_classes       = name_classes
        self.image_ids          = image_ids
        self.dataset_path       = dataset_path
        self.log_dir            = log_dir
        self.cuda               = cuda
        self.miou_out_path      = miou_out_path
        self.eval_flag          = eval_flag
        self.period             = period
        self.rgbd = rgbd
        self.npy = True
        # print(image_ids)
        self.image_ids = [image_id.split()[0] for image_id in image_ids if image_id.strip()]
        self.mious = [0]
        self.mpas = [0]
        self.accs = [0]
        self.epoches = [0]


        if self.eval_flag:
            with open(os.path.join(self.log_dir, "epoch_miou.txt"), 'a') as f:
                f.write(str(0))
                f.write("\n")
            with open(os.path.join(self.log_dir, "epoch_mPA.txt"), 'a') as f:
                f.write(str(0))
                f.write("\n")
            with open(os.path.join(self.log_dir, "epoch_Acc.txt"), 'a') as f:
                f.write(str(0))
                f.write("\n")
            with open(os.path.join(self.log_dir, "epoch_classes.txt"), 'a') as f:
                f.write(str(0))
                f.write("\n")


    def show_config(self, **kwargs):

        print('Configurations:')
        print('-' * 70)
        print('|%25s | %40s|' % ('keys', 'values'))
        print('-' * 70)
        for key, value in kwargs.items():
            print('|%25s | %-40s|' % (str(key), str(value)))
        print('-' * 70)

        file_path = self.log_dir + "/configs.txt"
        with open(file_path, 'w') as file:
            file.write('Configurations:\n')
            for key, value in kwargs.items():
                file.write('|%25s | %-40s|\n' % (str(key), str(value)))


    def get_miou_rgbd(self, image, depth, is_npy =False, dual = False):
        #---------------------------------------------------------#
        #   在这里将图像转换成RGB图像，防止灰度图在预测时报错。
        #   代码仅仅支持RGB图像的预测，所有其它类型的图像都会转化成RGB
        #---------------------------------------------------------#
        # image       = cvtColor(image)

        orininal_h  = np.array(image).shape[0]
        orininal_w  = np.array(image).shape[1]
        #---------------------------------------------------------#
        #   给图像增加灰条，实现不失真的resize
        #   也可以直接resize进行识别
        #---------------------------------------------------------#
        image_data, nw, nh = resize_image(image, (self.input_shape[1], self.input_shape[0]))
        if is_npy:
            depth_data, _, _ = resize_image(depth, (self.input_shape[1], self.input_shape[0]), is_npy=1)
            depth_data = preprocess_depth_npy(depth_data)
        else:
            depth_data, _, _ = resize_image(depth, (self.input_shape[1], self.input_shape[0]), is_label=1)
            depth_data = preprocess_depth(depth_data)
        #---------------------------------------------------------#
        #   添加上batch_size维度
        #---------------------------------------------------------#
        # image_data  = np.expand_dims(np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)), 0)
        image_data = preprocess_input(np.array(image_data, np.float64))
        if dual:
            images = torch.from_numpy(np.expand_dims(np.transpose(np.array(image_data, np.float32), [2, 0, 1]), 0))
            depth_data = np.expand_dims(depth_data, -1)
            depths = torch.from_numpy(np.expand_dims(np.transpose(np.array(depth_data, np.float32), [2, 0, 1]), 0))

        else:
            rgbd_data = np.dstack((image_data, depth_data))
            rgbd_data = np.expand_dims(np.transpose(np.array(rgbd_data, np.float32), [2, 0, 1]), 0)
            # print(rgbd_data.shape)

        with torch.no_grad():
            #---------------------------------------------------#
            if dual:
                if self.cuda:
                    images = images.cuda()
                    depths = depths.cuda()
                pr = self.net(images, depths)[0]

            else:
                images = torch.from_numpy(rgbd_data)
                if self.cuda:
                    images = images.cuda()
                pr = self.net(images)[0]
            #---------------------------------------------------#
            #   取出每一个像素点的种类
            #---------------------------------------------------#
            pr = F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy()
            #--------------------------------------#
            #   将灰条部分截取掉
            #--------------------------------------#
            pr = pr[int((self.input_shape[0] - nh) // 2) : int((self.input_shape[0] - nh) // 2 + nh), \
                    int((self.input_shape[1] - nw) // 2) : int((self.input_shape[1] - nw) // 2 + nw)]
            #---------------------------------------------------#
            #   进行图片的resize
            #---------------------------------------------------#
            pr = cv2.resize(pr, (orininal_w, orininal_h), interpolation = cv2.INTER_LINEAR)
            #---------------------------------------------------#
            #   取出每一个像素点的种类
            #---------------------------------------------------#
            pr = pr.argmax(axis=-1)
        image = np.uint8(pr)

        return image

    def get_miou_png(self, image, depth=None, aux_branch=False):
        #---------------------------------------------------------#
        #   在这里将图像转换成RGB图像，防止灰度图在预测时报错。
        #   代码仅仅支持RGB图像的预测，所有其它类型的图像都会转化成RGB
        #---------------------------------------------------------#
        image       = cvtColor(image)

        orininal_h  = np.array(image).shape[0]
        orininal_w  = np.array(image).shape[1]
        #---------------------------------------------------------#
        #   给图像增加灰条，实现不失真的resize
        #   也可以直接resize进行识别
        #---------------------------------------------------------#
        image_data, nw, nh  = resize_image(image, (self.input_shape[1], self.input_shape[0]))
        #---------------------------------------------------------#
        #   添加上batch_size维度
        #---------------------------------------------------------#
        image_data  = np.expand_dims(np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)), 0)

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()
                
            #---------------------------------------------------#
            #   图片传入网络进行预测
            #---------------------------------------------------#
            pr = self.net(images)
            #---------------------------------------------------#

            if len(pr) == 2:
                pr = pr[1]
            pr = pr[0]

            #   取出每一个像素点的种类
            #---------------------------------------------------#
            pr = F.softmax(pr.permute(1, 2, 0),dim=-1).cpu().numpy()
            #--------------------------------------#
            #   将灰条部分截取掉
            #--------------------------------------#
            pr = pr[int((self.input_shape[0] - nh) // 2) : int((self.input_shape[0] - nh) // 2 + nh), \
                    int((self.input_shape[1] - nw) // 2) : int((self.input_shape[1] - nw) // 2 + nw)]
            #---------------------------------------------------#
            #   进行图片的resize
            #---------------------------------------------------#
            pr = cv2.resize(pr, (orininal_w, orininal_h), interpolation = cv2.INTER_LINEAR)
            #---------------------------------------------------#
            #   取出每一个像素点的种类
            #---------------------------------------------------#
            pr = pr.argmax(axis=-1)
        # image = Image.fromarray(np.uint8(pr))
        image = np.uint8(pr)
        return image


    def on_epoch_end(self, epoch, model_eval, dual = False, vis=True, aux_branch=False, test_flag=False):
        color_map = {
        1: [255, 0, 0],
        2: [0, 255, 0],
        3: [0, 0, 255],
        4: [200, 0, 255]
        }
        inference_times = []
        first_inference = True

        if epoch % self.period == 0 and self.eval_flag or test_flag:
            self.net    = model_eval
            gt_dir      = os.path.join(self.dataset_path, "masks/")
            pred_dir    = os.path.join(self.miou_out_path, 'detection-results')
            if not os.path.exists(self.miou_out_path):
                os.makedirs(self.miou_out_path)
            if not os.path.exists(pred_dir):
                os.makedirs(pred_dir)
            print("Get miou.")
            for image_id in tqdm(self.image_ids):
                #-------------------------------#
                #   从文件中读取图像
                #-------------------------------#
                image_path  = os.path.join(self.dataset_path, "images/"+image_id+".jpg")
                src_image       = cv2.imread(image_path)
                start_time = time.time()  # 推理开始时间
                if self.rgbd:
                    if self.npy:
                        depth_npy_path = os.path.join(self.dataset_path, "depth_npy/"+image_id.replace("_color", "_depth")+ ".npy")
                        depth_image = np.load(depth_npy_path)
                    else:
                        depth_path = os.path.join(self.dataset_path, "depth/"+image_id.replace("_color", "_depth") +".jpg")
                        depth_image = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)

                    image = self.get_miou_rgbd(src_image, depth_image, is_npy=self.npy, dual=dual)
                else:
                    image = self.get_miou_png(src_image, aux_branch=aux_branch)
                end_time = time.time()  # 推理结束时间
                # print((end_time - start_time)*1000)
                if not first_inference:
                    # 如果不是第一次推理，记录时间差
                    inference_times.append(end_time - start_time)
                else:
                    # 如果是第一次推理，将标志设置为False，不记录时间
                    first_inference = False

                cv2.imwrite(os.path.join(pred_dir, image_id + ".png"), image)
                if vis:
                    pred_path = os.path.join(self.log_dir, "predict_output")
                    if not os.path.exists(pred_path):
                        os.makedirs(pred_path)

                    h, w = image.shape
                    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
                    for class_idx, color in color_map.items():
                        color_mask[image == class_idx] = color

                    # 将原图和彩色掩码融合
                    alpha = 0.7  # 调整透明度，0表示完全透明，1表示完全不透明
                    overlay = cv2.addWeighted(src_image, 1 - alpha, color_mask, alpha, 0)
                    cv2.imwrite(os.path.join(pred_path, image_id + ".png"), overlay)

            print("Calculate miou.")
            _, IoUs, PA_Recall, Precision, per_Accuracy = compute_mIoU(gt_dir, pred_dir, self.image_ids, self.num_classes, self.name_classes)  # 执行计算mIoU的函数
            temp_miou = np.nanmean(IoUs) * 100
            temp_mpa = np.nanmean(PA_Recall) * 100
            temp_acc = per_Accuracy * 100
            self.mious.append(temp_miou)
            self.mpas.append(temp_mpa)
            self.accs.append(temp_acc)
            self.epoches.append(epoch)

            if inference_times:  # 确保有推理时间记录
                # 计算平均推理时间（排除第一次推理）
                average_inference_time = np.mean(inference_times)
                print(f"Average Inference Time (excluding the first inference): {average_inference_time*1000:.4f} ms")
            else:
                print("No inference times were recorded.")

            with open(os.path.join(self.log_dir, "epoch_miou.txt"), 'a') as f:
                f.write(str(epoch)+": "+str(temp_miou))
                f.write("\n")
            with open(os.path.join(self.log_dir, "epoch_mPA.txt"), 'a') as f:
                f.write(str(epoch)+": "+str(temp_mpa))
                f.write("\n")
            with open(os.path.join(self.log_dir, "epoch_Acc.txt"), 'a') as f:
                f.write(str(epoch)+": "+str(temp_acc))
                f.write("\n")

            with open(os.path.join(self.log_dir, "epoch_classes.txt"), 'a') as f:
                f.write(str(epoch) +": ")
                for ind_class in range(self.num_classes):
                    cls_metrics_str = str(self.name_classes[ind_class] + ':\tIou-' + str(round(IoUs[ind_class] * 100, 2)) + '; Recall (equal to the PA)-' + str(round(PA_Recall[ind_class] * 100, 2)) + '; Precision-' + str(round(Precision[ind_class] * 100, 2))+ " || ")
                    f.write(cls_metrics_str)
                f.write("\n")


            # Plot MIOU curve
            plt.figure()
            # plt.rcParams['font.family'] = 'Times New Roman'
            plt.plot(self.epoches, self.mious, 'red', linewidth=2, label='train miou')
            plt.grid(True)
            plt.xlabel('Epoch')
            plt.ylabel('Miou')
            plt.title('A Miou Curve')
            plt.legend(loc="lower right")
            plt.savefig(os.path.join(self.log_dir, "epoch_curve_miou.png"))
            plt.cla()

            # Plot MPA curve
            plt.plot(self.epoches, self.mpas, 'blue', linewidth=2, label='MPA')
            plt.grid(True)
            plt.xlabel('Epoch')
            plt.ylabel('mPA')
            plt.title('mPA Curve')
            plt.legend(loc="lower right")
            # min_mpa = min(self.mpas)
            # max_mpa = max(self.mpas)
            # plt.yticks(np.arange(min_mpa, max_mpa + 0.1, 0.1))

            plt.savefig(os.path.join(self.log_dir, "epoch_curve_mpa.png"))
            # Clear the current axis to prepare for the next plot
            plt.cla()

             # Plot ACC curve
            plt.figure()
            plt.plot(self.epoches, self.accs, 'green', linewidth=2, label='ACC')
            plt.grid(True)
            plt.xlabel('Epoch')
            plt.ylabel('ACC')
            plt.title('ACC Curve')
            plt.legend(loc="lower right")
            plt.savefig(os.path.join(self.log_dir, "epoch_curve_acc.png"))

            plt.close("all")

            print("Get miou done.")
            shutil.rmtree(self.miou_out_path)
