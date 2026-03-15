# -*- coding: UTF-8 -*-  
# @Time : 2022/7/31 17:35
# @File : torchvision_test.py
# @Software: PyCharm
import torchvision
import ssl
from tensorboardX import SummaryWriter

img_list = []
target_list = []
dataset_transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])
ssl._create_default_https_context = ssl._create_unverified_context
train_dataset = torchvision.datasets.CIFAR10(root='./datasets', train=True, transform=dataset_transform,download=True)
test_dataset = torchvision.datasets.CIFAR10(root='./datasets', train=False, transform=dataset_transform, download=True)
# img, target = train_dataset[0]
# print(type(train_dataset))
# print(train_dataset[0])
# print(train_dataset.classes)
# print(train_dataset.classes[target])
# img.show()
print(type(train_dataset[0][0]))
writer = SummaryWriter("cifar")
for i in range(10):
    img, target = train_dataset[i]
    writer.add_image("test_img", img, i)
    img_list.append(img)
    target_list.append(target)
print(target_list)
writer.close()
