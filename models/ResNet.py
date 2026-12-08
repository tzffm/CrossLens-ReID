from __future__ import absolute_import

import torch
from torch import nn
from torch.nn import functional as F
import torchvision
from IPython import embed

from aligned.HorizontalMaxPool2D import HorizontalMaxPool2d

__all__ = ['ResNet50', 'ResNet101']

class ResNet50(nn.Module):
    def __init__(self, num_classes, loss={'softmax'}, aligned=False, **kwargs):  #分类数，
        super(ResNet50, self).__init__()
        self.loss = loss
        use_pretrained = kwargs.pop('pretrained', True)
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if use_pretrained else None
        resnet50 = torchvision.models.resnet50(weights=weights) #预加载imagenet数据集pretrain的模型参数作为初始化参数
        self.base = nn.Sequential(*list(resnet50.children())[:-2]) #剔除网络最后两层pooling和linear  batch_size*channel*h*w
        self.classifier = nn.Linear(2048, num_classes) #重新定义全连接层，分类
        self.feat_dim = 2048 # feature dimension
        self.aligned = aligned  #是否aligned
        self.horizon_pool = HorizontalMaxPool2d() #水平池化
        if self.aligned:
            self.bn = nn.BatchNorm2d(2048)     #BatchNormalization
            self.relu = nn.ReLU(inplace=True)
            self.conv1 = nn.Conv2d(2048, 128, kernel_size=1, stride=1, padding=0, bias=True) # 1*1卷积     c2048——>128

    def forward(self, x):  #前传 [32, 3, 256, 128]

        x = self.base(x)          #([32, 2048, 8, 4])
        #local feature
        if not self.training:                                # 测试  #([32, 2048, 8, 1])
            lf = self.horizon_pool(x)
        if self.aligned and self.training:                         #训练且使用local
            lf = self.bn(x)
            lf = self.relu(lf)
            lf = self.horizon_pool(lf)                      #([32, 2048, 8, 1])
            lf = self.conv1(lf)                                # ([32, 128, 8, 1])
        if self.aligned or not self.training:                   #使用local或测试
            lf = lf.view(lf.size()[0:3])                     #展平([32, 128, 8])
            lf = lf / torch.pow(lf,2).sum(dim=1, keepdim=True).clamp(min=1e-12).sqrt()  #a/||a||  归一化
         #global feature
        x = F.avg_pool2d(x, x.size()[2:])                      ##池化(32,2048,8,4)--->(32,2048,1,1)
        f = x.view(x.size(0), -1)                               #(32,2048)
        #f = 1. * f / (torch.norm(f, 2, dim=-1, keepdim=True).expand_as(f) + 1e-12)
        if not self.training:                       #测试模式 返回feature local-feature
            return f,lf
        y = self.classifier(f)
        if self.loss == {'softmax'}:
            return y #输出预测pid
        elif self.loss == {'metric'}:
            if self.aligned: return  f, lf
            return f
        elif self.loss == {'softmax', 'metric'}:  #√
            if self.aligned: return y, f, lf     #训练模式 返回预测pid feature local-feature
            return y, f
        else:
            raise KeyError("Unsupported loss: {}".format(self.loss))






















class ResNet101(nn.Module):
    def __init__(self, num_classes, loss={'softmax'}, aligned=False, **kwargs):
        super(ResNet101, self).__init__()
        self.loss = loss
        use_pretrained = kwargs.pop('pretrained', False)
        weights = torchvision.models.ResNet101_Weights.IMAGENET1K_V2 if use_pretrained else None
        resnet101 = torchvision.models.resnet101(weights=weights)
        self.base = nn.Sequential(*list(resnet101.children())[:-2])
        self.classifier = nn.Linear(2048, num_classes)
        self.feat_dim = 2048 # feature dimension
        self.aligned = aligned
        self.horizon_pool = HorizontalMaxPool2d()
        if self.aligned:
            self.bn = nn.BatchNorm2d(2048)
            self.relu = nn.ReLU(inplace=True)
            self.conv1 = nn.Conv2d(2048, 128, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):
        x = self.base(x)
        if not self.training:
            lf = self.horizon_pool(x)
        if self.aligned:
            lf = self.bn(x)
            lf = self.relu(lf)
            lf = self.horizon_pool(lf)
            lf = self.conv1(lf)
        if self.aligned or not self.training:
            lf = lf.view(lf.size()[0:3])
            lf = lf / torch.pow(lf, 2).sum(dim=1, keepdim=True).clamp(min=1e-12).sqrt()
        x = F.avg_pool2d(x, x.size()[2:])
        f = x.view(x.size(0), -1)
        # f = 1. * f / (torch.norm(f, 2, dim=-1, keepdim=True).expand_as(f) + 1e-12)
        if not self.training:
            return f, lf
        y = self.classifier(f)
        if self.loss == {'softmax'}:
            return y
        elif self.loss == {'metric'}:
            if self.aligned: return f, lf
            return f
        elif self.loss == {'softmax', 'metric'}:
            if self.aligned: return y, f, lf
            return y, f
        else:
            raise KeyError("Unsupported loss: {}".format(self.loss))
