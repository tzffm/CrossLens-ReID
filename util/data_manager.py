from __future__ import print_function, absolute_import
import os
import glob
import re
import sys
import urllib
import tarfile
import zipfile
import os.path as osp
from scipy.io import loadmat
import numpy as np
import h5py
# from scipy.misc import imsave
import cv2 as cv
from util.utils import mkdir_if_missing, write_json, read_json
from IPython import embed
"""Image ReID"""

class Market1501(object):
    """  
    # identities: 1501 (+1 for background)
    # images: 12936 (train) + 3368 (query) + 15913 (gallery)
    """
    dataset_dir = 'market1501'

    def __init__(self, root , **kwargs):
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'train')
        self.query_dir = osp.join(root, 'market1501', 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'gallery')
        self._check_before_run() #训练前检查路径是否正确

        train, num_train_pids, num_train_imgs = self._process_dir(self.train_dir, relabel=True)   #[(path, pid, camid)] npid nimage  relabel重新编码
        query, num_query_pids, num_query_imgs = self._process_dir(self.query_dir, relabel=False)
        gallery, num_gallery_pids, num_gallery_imgs = self._process_dir(self.gallery_dir, relabel=False)
        num_total_pids = num_train_pids + num_query_pids   #all npid
        num_total_imgs = num_train_imgs + num_query_imgs + num_gallery_imgs   #all  nimage

        print("=> Market1501 loaded")
        print("Dataset statistics:")
        print("  ------------------------------")
        print("  subset   | # ids | # images")
        print("  ------------------------------")
        print("  train    | {:5d} | {:8d}".format(num_train_pids, num_train_imgs))
        print("  query    | {:5d} | {:8d}".format(num_query_pids, num_query_imgs))
        print("  gallery  | {:5d} | {:8d}".format(num_gallery_pids, num_gallery_imgs))
        print("  ------------------------------")
        print("  total    | {:5d} | {:8d}".format(num_total_pids, num_total_imgs))
        print("  ------------------------------")

        self.train = train    #[(path, pid, camid)]  ('F:/AI\\Reid\\market1501\\bounding_box_train\\0117_c1s1_019601_02.jpg',5,0)
        self.query = query
        self.gallery = gallery

        self.num_train_pids = num_train_pids  #751
        self.num_query_pids = num_query_pids  #750
        self.num_gallery_pids = num_gallery_pids #751



    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))

    def _process_dir(self, dir_path, relabel=False):  #处理路径F:\AI\Reid\market1501\bounding_box_train/0002_c1s1_000451_03.jpg
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))  #所有.jpg图片路径列表
        pattern = re.compile(r'([-\d]+)_c(\d)') #获得标注信息0002_c1
        pid_container = set()
        for img_path in img_paths:
            match = pattern.search(img_path)
            if match is None:
                continue
            pid, _ = map(int, match.groups())
            if pid == -1: continue
            pid_container.add(pid)  #去除重复pid  751个 0-1500
        pid2label = {pid:label for label, pid in enumerate(pid_container)}  #字典  为pid重新编码0-750中间无空位
        dataset = []
        for img_path in img_paths:
            match = pattern.search(img_path)
            if match is None:
                continue
            pid, camid = map(int, match.groups())
            if pid == -1: continue  # 忽略垃圾图片
            assert 0 <= pid <= 1501  # pid=0是背景图片 0=<pid<=1501则正常运行，否则抛出异常
            assert 1 <= camid <= 6
            camid -= 1 # 使camid索引从0开始
            if relabel: pid = pid2label[pid]
            dataset.append((img_path, pid, camid))

        num_pids = len(pid_container)
        num_imgs = len(dataset)

        return dataset, num_pids, num_imgs  #[(path, pid, camid)]

"""Create dataset"""

__img_factory = {
    'market1501': Market1501,
}

__vid_factory = {
}

def get_names():  #数据集名称
    return list(__img_factory.keys()) + list(__vid_factory.keys())

def init_img_dataset(name, **kwargs):  #初始化数据集
    if name not in __img_factory.keys():
        raise KeyError("Invalid dataset, got '{}', but expected to be one of {}".format(name, __img_factory.keys()))

    return __img_factory[name](**kwargs)  #Market1501(root,split_id)  F:/AI\Reid  0





def init_vid_dataset(name, **kwargs):
    if name not in __vid_factory.keys():
        raise KeyError("Invalid dataset, got '{}', but expected to be one of {}".format(name, __vid_factory.keys()))
    return __vid_factory[name](**kwargs)






























