# -*- coding: UTF-8 -*-  
# @Time : 2022/8/1 15:08
# @File : NNmodule.py
# @Software: PyCharm
import torch
from torch import nn


# 继承nn.Module这个类
class Tudui(nn.Module):
    def __init__(self):
        super(Tudui, self).__init__()

    def forward(self, x):
        y = x + 1
        return y


tudui = Tudui()
x = torch.tensor(1.0)  # 定义tensor类型
output = tudui(x)
print(output)