# -*- coding: UTF-8 -*-  
# @Time : 2022/8/1 22:55
# @File : nn_loss.py
# @Software: PyCharm
import torch
from torch.nn import L1Loss, MSELoss

inputs = torch.tensor([1, 2, 3], dtype=torch.float32)
target = torch.tensor([1, 1, 5], dtype=torch.float32)

inputs = torch.reshape(inputs, (1, 1, 1, 3))
target = torch.reshape(target, (1, 1, 1, 3))



loss = L1Loss()
result = loss(inputs, target)
print(result)
loss_mse = MSELoss()
result_mse = loss_mse(inputs, target)
print(result_mse)