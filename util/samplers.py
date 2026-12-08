from __future__ import absolute_import
from collections import defaultdict
import numpy as np

import torch
from torch.utils.data.sampler import Sampler
from IPython import embed
class RandomIdentitySampler(Sampler):
    """n个行人id，每个行人选取k张图片
        data_source (Dataset): dataset to sample from.
        num_instances (int): number of instances per identity.
    """
    def __init__(self, data_source, num_instances=4):  #  每个batch 8个pid 每个id有4张图片
        self.data_source = data_source #dataset.train
        self.num_instances = num_instances
        self.index_dic = defaultdict(list)  #字典，value是个列表，可以用append添加
        for index, (_, pid, _) in enumerate(data_source):
            self.index_dic[pid].append(index)  #得到每个pid的图片序号{0：[],1:[],……}
        self.pids = list(self.index_dic.keys()) #0-750
        self.num_identities = len(self.pids)  #751


    def __iter__(self):  #list  生成迭代对象
        indices = torch.randperm(self.num_identities)  #shuffle pid打乱顺序
        ret = []  #按shuffle 过的pid排序的图片列表
        for i in indices:
            pid = self.pids[i]  #当前pid
            t = self.index_dic[pid]  #属于当前id的所有图片序号
            replace = False if len(t) >= self.num_instances else True  #当前pid的所有图片数<采样图片数replace=True，允许重复
            t = np.random.choice(t, size=self.num_instances, replace=replace) #从t张图片中挑出num_instances(4)张图片，replaces是否有重复
            ret.extend(t)  # 列表  3004=751*4个图片序号
        return iter(ret)  #迭代器

    def __len__(self):
        return self.num_identities * self.num_instances  #751*4