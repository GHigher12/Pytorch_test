# -*- coding: UTF-8 -*-  
# @Time : 2022/8/2 10:00
# @File : model_save.py
# @Software: PyCharm
import torch
from torch import nn
from torch.nn import Conv2d
import torchvision
# train_data = torchvision.datasets.ImageNet("./Image_Net", split='train', transform=torchvision.transforms.ToTensor())
vgg16 = torchvision.models.vgg16(pretrained=False)
# 保存方式1
torch.save(vgg16, "vgg16_method1.pth")
# 保存方式2
torch.save(vgg16.state_dict(), "vgg16_method2.pth")


# 缺陷
class conv(nn.Module):
    def __init__(self):
        super(conv, self).__init__()
        self.conv1 = Conv2d(3, 32, kernel_size=3)

    def forward(self, x):
        return self.conv1(x)


test = conv()
torch.save(test, "conv_method.pth")
