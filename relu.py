# -*- coding: UTF-8 -*-  
# @Time : 2022/8/1 17:54
# @File : relu.py
# @Software: PyCharm
import torch
import torchvision
from torch import nn
from tensorboardX import SummaryWriter
from torch.nn import ReLU
from torch.utils.data import DataLoader

x = torch.tensor([[1, 0.5], [-1, 3]])
x = torch.reshape(x, [-1, 1, 2, 2])
print(x.shape)
dataset = torchvision.datasets.CIFAR10("./datasets", train=False, transform=torchvision.transforms.ToTensor())
dataloader = DataLoader(dataset, batch_size=64)


class Relu_Conv(nn.Module):
    def __init__(self):
        super(Relu_Conv, self).__init__()
        self.relu = ReLU()  # inplace为True替换原始数据

    def forward(self, a):
        # ReLU函数阶段函数,<0为0，>0为原值
        b = self.relu(a)
        return b


relu = Relu_Conv()
writer = SummaryWriter("Relu")
# y = relu(x)
# print(y)
i = 1
for data in dataloader:
    img, target = data
    output = relu(img)
    writer.add_images("img", img, i)
    writer.add_images("output", output, i)
    i += 1

writer.close()