# -*- coding: UTF-8 -*-  
# @Time : 2022/8/2 20:34
# @File : train_gpu_1.py
# @Software: PyCharm
import torch
import torchvision
from torch import nn
from tensorboardX import SummaryWriter
from torch.nn import Conv2d, MaxPool2d, Flatten, Linear, Sequential
from torch.utils.data import DataLoader
import time
train_data = torchvision.datasets.CIFAR10("./datasets", train=True, transform=torchvision.transforms.ToTensor())
test_data = torchvision.datasets.CIFAR10("./datasets", train=False, transform=torchvision.transforms.ToTensor())
# length长度
train_data_size = len(train_data)
test_data_size = len(test_data)
print("训练数据集的长度为:{}".format(train_data_size))
print("测试数据集的长度为:{}".format(test_data_size))
# 利用DataLoader来加载数据集
train_dataloader = DataLoader(train_data, batch_size=64)
test_dataloader = DataLoader(test_data, batch_size=64)


# 搭建神经网络
class cifiar(nn.Module):
    def __init__(self):
        super(cifiar, self).__init__()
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


# 创建网络模型
nn_cifai = cifiar()
if torch.cuda.is_available():
    nn_cifai = nn_cifai.cuda()
# 损失函数
loss_fn = nn.CrossEntropyLoss()
if torch.cuda.is_available():
    loss_fn = loss_fn.cuda()
# 优化器
learning_rate = 1e-2
optimizer = torch.optim.SGD(nn_cifai.parameters(), lr=learning_rate)

# 设置训练网络的一些参数
# 记录训练的次数
total_train_step = 0
total_test_step = 0
# 训练的论数
epoch = 10

# 添加tensorboard
writer = SummaryWriter("log_train")
start = time.time()
for i in range(epoch):
    print("---------第{}轮训练开始---------".format(i+1))
    # 训练步骤开始
    for data in train_dataloader:
        img, target = data
        if torch.cuda.is_available():
            img = img.cuda()
            target = target.cuda()

        output = nn_cifai(img)
        loss = loss_fn(output, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_train_step = total_train_step + 1
        if total_train_step % 100 == 0:
            print("训练次数:{}, Loss:{}".format(total_train_step, loss.item()))
            writer.add_scalar("train_loss", loss.item(), total_train_step)

    # 测试步骤开始
    total_test_loss = 0
    total_accuracy = 0
    with torch.no_grad():
        for data in test_dataloader:
            img, target = data
            if torch.cuda.is_available():
                img = img.cuda()
                target = target.cuda()

            output = nn_cifai(img)
            loss = loss_fn(output, target)
            total_test_loss = total_test_loss + loss.item()
            accuray = (output.argmax(1)==target).sum()
            total_accuracy = total_accuracy + accuray
    print("整体测试集上的Loss:{}".format(total_test_loss))
    print("整体测试集的正确率:{}".format(total_accuracy/test_data_size))
    writer.add_scalar("test_loss", total_test_loss, total_train_step)
    total_test_step += 1

    # torch.save(nn_cifai, "cifar_{}.pth".format(i))
    print("模型已保存")
end = time.time()
print("GPU运行时间为{:.2f}s".format(end-start))

writer.close()
