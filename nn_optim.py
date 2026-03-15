# -*- coding: UTF-8 -*-  
# @Time : 2022/8/2 9:35
# @File : nn_optim.py
# @Software: PyCharm
# -*- coding: UTF-8 -*-
# @Time : 2022/8/1 23:20
# @File : nn_losss_network.py
# @Software: PyCharm
import torch
import torchvision
from tensorboardX import SummaryWriter
from torch import nn
from torch.nn import Conv2d, MaxPool2d, Flatten, Linear, Sequential
from torch.utils.data import DataLoader

dataset = torchvision.datasets.CIFAR10("./datasets", train=False, transform=torchvision.transforms.ToTensor())
dataloader = DataLoader(dataset, batch_size=1)
class GHigher(nn.Module):
    def __init__(self):
        super(GHigher, self).__init__()
        # Sequential
        self.model = Sequential(
            Conv2d(3, 32, 5, padding=2),
            MaxPool2d(2),
            Conv2d(32, 32, 5, padding=2),
            MaxPool2d(2),
            Conv2d(32, 64, 5, padding=2),
            MaxPool2d(2),
            Flatten(),
            Linear(1024, 64),
            Linear(64, 10)
        )

    def forward(self, x):
        x = self.model(x)
        return x


net_gh = GHigher()
loss = nn.CrossEntropyLoss()
optim = torch.optim.SGD(GHigher.parameters(), lr=0.01)
writer = SummaryWriter("logs_seq")
for data in dataloader:
    img, target = data
    output = net_gh(img)
    result = loss(output, target)
    optim.zero_grad()
    result.backward()
    optim.step()

writer.close()
