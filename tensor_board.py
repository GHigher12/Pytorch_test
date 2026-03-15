# -*- coding: UTF-8 -*-  
# @Time : 2022/7/30 20:17
# @File : tensor_board.py
# @Software: PyCharm
from tensorboardX import SummaryWriter
import cv2
# from torchvision import transforms
writer = SummaryWriter("logs")
img = cv2.imread("dataset/train/ants/0013035.jpg")
img1 = cv2.imread("dataset/train/ants/6743948_2b8c096dda.jpg")
img2 = cv2.imread("dataset/train/bees/17209602_fe5a5a746f.jpg")
# img_RGB = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
# tran = transforms.ToTensor()
# img_tensor = tran(img)s
print(type(img))
print(img.shape)
writer.add_image("ants", img, 1, dataformats='HWC')
writer.add_image("ants", img1, 2, dataformats='HWC')
writer.add_image("bees", img2, 1, dataformats='HWC')
for i in range(100):
    writer.add_scalar("y=x**2", i ** 2, i)

writer.close()
