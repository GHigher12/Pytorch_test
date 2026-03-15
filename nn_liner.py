# -*- coding: UTF-8 -*-  
# @Time : 2022/8/1 20:54
# @File : nn_liner.py
# @Software: PyCharm
# Y = KX+b
import torch
import torchvision
from torch import nn
from torch.nn import Linear
from torch.utils.data import DataLoader

dataset = torchvision.datasets.CIFAR10("./datasets", train=False, transform=torchvision.transforms.ToTensor())

dataloader = DataLoader(dataset, batch_size=64, drop_last=True)


class GHigher(nn.Module):
    def __init__(self):
        super(GHigher, self).__init__()
        self.liner = Linear(196608, 10)

    def forward(self, x):
        output = self.liner(x)
        return output


i = 0
line = GHigher()
for data in dataloader:
    img, target = data
    output = torch.reshape(img, (1, 1, 1, -1))
    print(img.shape)
    output = line(output)
    print(output.shape)

