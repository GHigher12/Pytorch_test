# -*- coding: UTF-8 -*-  
# @Time : 2022/7/30 16:51
# @File : demo01.py.py
# @Software: PyCharm
from torch.utils.data import Dataset
import cv2 as cv
import os


class MyData(Dataset):
    def __init__(self, root_dir, label_dir):
        self.root_dir = root_dir
        self.label_dir = label_dir
        self.path = os.path.join(self.root_dir, self.label_dir)
        self.img_path = os.listdir(self.path)

    def __getitem__(self, idx):
        # img_path = "dataset/train/ants"
        img_name = self.img_path[idx]
        img_item_path = os.path.join(self.root_dir, self.label_dir, img_name)
        img = cv.imread(img_item_path)
        label = self.label_dir
        return img, label

    def __len(self):
        return len(self.img_path)


def img_show(name, img):
    cv.imshow(name, img)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    root_dir = "dataset/train"
    ants_label_dir = "ants"
    bees_label_dir = "bees"
    ants_dataset = MyData(root_dir, ants_label_dir)
    img, label = ants_dataset[0]
    print(type(img))
    img_show("ants", img)
