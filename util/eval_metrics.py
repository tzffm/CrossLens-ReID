from __future__ import print_function, absolute_import
import numpy as np
import copy
from collections import defaultdict
import sys
from IPython import embed

#                     (3368,) (15913,)
def evaluate(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50):
    num_q, num_g = distmat.shape  #3368*15913
    if num_g < max_rank:                        #若gallery数据少于max_rank，则将max_rank设为gallery数据数量num_g
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(num_g))
    indices = np.argsort(distmat, axis=1)      #将矩阵的值按行由小到大排列，返回索引值  (3368, 15913) 对每一个query的图片，将它与gallery图片的距离排序。
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)  # matches矩阵第i行第j个元素代表query第i个行人ID与gallery中于其距离第j近的数据行人ID是否相同
#(3368, 15913)   (3368, 15913)     (3368,)-->(3368, 1)增加1维
# compute cmc curve for each query
    all_cmc = []                                             #记录每个query数据的CMC数据
    all_AP = []                                             #记录每个query数据的AP数据
    num_valid_q = 0.                                     # 记录有效的query数据总数
    for q_idx in range(num_q):                               #对于query集中的每个数据
        q_pid = q_pids[q_idx]                                #获取该数据的行人ID，camid
        q_camid = q_camids[q_idx]
        # #删除与该query数据相同摄像机ID、行人ID的数据。相同摄像机相同行人的gallery数据不符合跨摄像机的要求
        order = indices[q_idx]                                      #获得有关该数据的gallery数据距离排序
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)  #得到需要删除的元素的bool类型列表   15913
        keep = np.invert(remove)                                #对remove进行翻转得到可以保留的元素的bool类型列表 15913

        # compute cmc curve
        orig_cmc = matches[q_idx][keep] # #匹配矩阵只保留对应keep中为True的元素，得到该query数据的匹配列表(15905,)
        if not np.any(orig_cmc):        #如果该query数据的行人id未在可以保留的gallery集中出现，说明该query数据不符合CMC与mAP计算要求，直接跳过计算
            continue
        cmc = orig_cmc.cumsum()  #计算列表轴向的累加和
        cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank])  #1-50
        #计算每个query数据的AP
        num_valid_q += 1.
        num_rel = orig_cmc.sum() #每个query数据的正确匹配总数
        tmp_cmc = orig_cmc.cumsum() #计算匹配列表的叠加和
        tmp_cmc = [x / (i+1.) for i, x in enumerate(tmp_cmc)] #计算每次正确匹配的准确率
        tmp_cmc = np.asarray(tmp_cmc) * orig_cmc #将错误匹配的准确率置为0
        AP = tmp_cmc.sum() / num_rel  #计算平均准确度
        all_AP.append(AP)


    assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    all_cmc = np.asarray(all_cmc).astype(np.float32)
    all_cmc = all_cmc.sum(0) / num_valid_q
    mAP = np.mean(all_AP)

    return all_cmc, mAP

