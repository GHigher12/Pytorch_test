# -*- coding: UTF-8 -*-  
# @Time : 2022/8/1 17:32
# @File : maspooling.py
# @Software: PyCharm
import torch
import torchvision
from torch import nn
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from torch.nn import MaxPool2d

dataset = torchvision.datasets.CIFAR10("./datasets", train=False, transform=torchvision.transforms.ToTensor())

dataloader = DataLoader(dataset, batch_size=64)

input = torch.tensor([[1, 2, 0, 3, 1],
                      [0, 1, 2, 3, 1],
                      [1, 2, 1, 0, 0],
                      [5, 2, 3, 1, 1],
                      [2, 1, 0, 1, 1]], dtype=torch.float32)

input = torch.reshape(input, (-1, 1, 5, 5))

class Pool(nn.Module):
    def __init__(self):
        super(Pool, self).__init__()
        self.maxpool1 = MaxPool2d(kernel_size=3, ceil_mode=True)

    def forward(self, x):
        y = self.maxpool1(x)
        return y


writer = SummaryWriter("maxpool")
pool = Pool()
# output = pool(input)
# print(output)
i = 1
for data in dataloader:
    img, target = data
    output = pool(img)
    writer.add_images("img", img, i)
    writer.add_images("output", output, i)
    i += 1

writer.close()
