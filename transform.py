# -*- coding: UTF-8 -*-  
# @Time : 2022/7/30 22:15
# @File : transform.py
# @Software: PyCharm
from tensorboardX import SummaryWriter
from torchvision import transforms
import cv2

writer = SummaryWriter("Tensor")
img_path = "dataset/train/ants/36439863_0bec9f554f.jpg"
img = cv2.imread(img_path)
tensor = transforms.ToTensor()
tensor_img = tensor(img)  # 将图像从numpy转换为Tensor类型
writer.add_image("tensor", tensor_img, 1)
print(tensor_img)
# Normalize归一化 output[channel] = (input[channel] - mean[channel]) / std[channel]
trans_norm = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
norm_img = trans_norm(tensor_img)
writer.add_image("norm", norm_img, 1)
# Resize
print(img.shape)
trans_resize = transforms.Resize((187.5, 250))
img_resize = trans_resize(img)
img_tendor_resize = tensor(img_resize)
writer.add_image("resize", img_tendor_resize, 1)
writer.close()