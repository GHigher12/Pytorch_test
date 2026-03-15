# -*- coding: UTF-8 -*-  
# @Time : 2022/8/1 16:24
# @File : nnConv2d.py
# @Software: PyCharm
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.nn import Conv2d
import torchvision
from tensorboardX import SummaryWriter

dataset = torchvision.datasets.CIFAR10('./datasets', train=False, transform=torchvision.transforms.ToTensor())

dataloader = DataLoader(dataset, batch_size=64)


class Convion(nn.Module):
    def __init__(self):
        super(Convion, self).__init__()
        self.conv1 = Conv2d(in_channels=3, out_channels=6, kernel_size=3, stride=1, padding=0)

    def forward(self, x):
        x = self.conv1(x)
        return x

writer = SummaryWriter("layer")
layer = Convion()
print(layer)
i = 0
for data in dataloader:
    imgs, targets = data
    output = layer(imgs)
    print(f"imgs.shape={imgs.shape}")
    print(f"output.shape={output.shape}")
    # torch.Size([64, 3, 32, 32])
    writer.add_images("imgs", imgs, i)
    # torch.Size([64, 6, 30, 30])
    output = torch.reshape(output, (-1, 3, 30, 30))
    writer.add_images("output", output, i)
    i += 1
