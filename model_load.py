# -*- coding: UTF-8 -*-  
# @Time : 2022/8/2 10:42
# @File : model_load.py
# @Software: PyCharm
import torch
import torchvision
from model_save import *
vgg16 = torchvision.models.vgg16(pretrained=False)
model1 = torch.load("vgg16_method1.pth")
print(model1)
model2 = torch.load("vgg16_method2.pth")
print(model2)
vgg16.load_state_dict(model2)
print(vgg16)
test_model = torch.load("conv_method.pth")
print(test_model)