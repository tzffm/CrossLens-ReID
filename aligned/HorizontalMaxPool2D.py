import torch.nn as nn
from IPython import embed
class HorizontalMaxPool2d(nn.Module):  #水平池化
    def __init__(self):
        super(HorizontalMaxPool2d, self).__init__()


    def forward(self, x):  #前传  feature map
        # embed()
        inp_size = x.size() #n*c*h*w [2, 2048, 8, 4]) 经过resnet50提取的特征
        return nn.functional.max_pool2d(input=x,kernel_size= (1, inp_size[3])) #用1*w的窗口进行pooling  n*  h个c*1的feature  n*c*local part