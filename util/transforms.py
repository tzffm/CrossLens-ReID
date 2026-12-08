from __future__ import absolute_import

from torchvision.transforms import *
from PIL import Image
import random
import numpy as np
from IPython import embed
class Random2DTranslation(object):
    """
    With a probability, first increase image size to (1 + 1/8), and then perform random crop.

    Args:
        height (int): target height.
        width (int): target width.
        p (float): probability of performing this transformation. Default: 0.5.
    """
    def __init__(self, height, width, p=0.5, interpolation=Image.BILINEAR):
        self.height = height
        self.width = width
        self.p = p
        self.interpolation = interpolation

    def __call__(self, img):
        """
        Args:
            img (PIL Image): Image to be cropped.

        Returns:
            PIL Image: Cropped image.
        """
        # embed()
        if random.random() < self.p:   #以p的概率进行数据增广
            return img.resize((self.width, self.height), self.interpolation) #直接resize
        new_width, new_height = int(round(self.width * 1.125)), int(round(self.height * 1.125)) #直接在原图像上裁剪
        resized_img = img.resize((new_width, new_height), self.interpolation)
        x_maxrange = new_width - self.width  #裁剪宽度
        y_maxrange = new_height - self.height #裁剪高度
        x1 = int(round(random.uniform(0, x_maxrange)))  #裁剪起始点
        y1 = int(round(random.uniform(0, y_maxrange)))  #均匀分布
        croped_img = resized_img.crop((x1, y1, x1 + self.width, y1 + self.height))
        return croped_img  #返回裁剪后的图片

if __name__ == '__main__':
    pass