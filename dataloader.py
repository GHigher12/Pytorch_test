# -*- coding: UTF-8 -*-  
# @Time : 2022/8/1 14:18
# @File : dataloader.py
# @Software: PyCharm
import torchvision
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter

test_data = torchvision.datasets.CIFAR10("./datasets", train=False, transform=torchvision.transforms.ToTensor())

test_loader = DataLoader(dataset=test_data, batch_size=64, shuffle=True, num_workers=0, drop_last=False)
writer = SummaryWriter("Loaders")
i = 0
for data in test_loader:
    imgs, targets = data
    writer.add_images("Load", imgs, i)
    i += 1
    # print(imgs.shape)
    # print(targets)

writer.close()
