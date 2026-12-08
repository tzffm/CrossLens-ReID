import torch
from IPython import embed

def euclidean_dist(x, y):  # 两张图片的欧式距离(a-b)2=a2+b2-2ab

    """x:  shape [m, d]  y: shape [n, d]      Returns:dist:  shape [m, n]"""
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    dist = xx + yy
    dist.addmm_(1, -2, x, y.t())
    dist = dist.clamp(min=1e-12).sqrt()
    return dist


def batch_euclidean_dist(x, y):  #  计算n张图片局部特征的欧式距离
  """
  Args:
    x:  shape [Batch size, Local part, Feature channel]  32*8*128
    y:  shape [Batch size, Local part, Feature channel]
  Returns:    dist: shape [Batch size, Local part, Local part] 32*8*8距离矩阵
  """
  assert len(x.size()) == 3
  assert len(y.size()) == 3
  assert x.size(0) == y.size(0)
  assert x.size(-1) == y.size(-1)

  N, m, d = x.size()
  N, n, d = y.size()

  # shape [N, m, n]
  xx = torch.pow(x, 2).sum(-1, keepdim=True).expand(N, m, n)  #torch.Size([32, 8, 8])
  yy = torch.pow(y, 2).sum(-1, keepdim=True).expand(N, n, m).permute(0, 2, 1)  #torch.Size([32, 8, 8])
  dist = xx + yy
  dist.baddbmm_( x, y.permute(0, 2, 1),beta=1,alpha=-2)   #x2+y2-2xy
  dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability   x-y
  return dist #torch.Size([32, 8, 8])

def shortest_dist(dist_mat):  #dist_mat  n个两张图片局部特征的距离矩阵 [m, n, N], 8*8*32
  m, n = dist_mat.size()[:2]
  dist = [[0 for _ in range(n)] for _ in range(m)]  #初始化距离矩阵m*n  从（0，0）-->（m,n）经过的所有路径的距离
  for i in range(m):
    for j in range(n):
      if (i == 0) and (j == 0):  #0,0
        dist[i][j] = dist_mat[i, j]  #dist_mat[i][j]
      elif (i == 0) and (j > 0): #(0,j)=(0,0)+(0,1)+……+(0,j-1)+(0,j)
        dist[i][j] = dist[i][j - 1] + dist_mat[i, j]
      elif (i > 0) and (j == 0):  #(i,0)=(0,0)+(1,0)+……+(i-1,0)+(i,0)
        dist[i][j] = dist[i - 1][j] + dist_mat[i, j]
      else:#(i,j)=
        dist[i][j] = torch.min(dist[i - 1][j], dist[i][j - 1]) + dist_mat[i, j]
  dist = dist[-1][-1]  #(7,7) dist矩阵的每个值代表从i到j 的最短路径
  return dist   #n张图片局部特征的最短距离从（0，0）到（H,H）  pytorch Variable, with shape [N]


def hard_example_mining(dist_mat, labels, return_inds=False):
  """For each anchor, find the hardest positive and negative sample.
    dist_mat: shape [N, N]  距离方阵32*32  labels: shape [N]   32张图片pid
    return_inds: whether to return  the indices. 是否返回挑出的图片序号
  Returns:
    dist_ap: pytorch Variable, distance(anchor, positive); shape [N]
    dist_an: pytorch Variable, distance(anchor, negative); shape [N]
    p_inds: pytorch LongTensor, with shape [N];  indices of selected hard positive samples; 
    n_inds: pytorch LongTensor, with shape [N]; indices of selected hard negative samples;
  NOTE: Only consider the case in which all labels have same num of samples,
    thus we can cope with all anchors in parallel.
  """
  assert len(dist_mat.size()) == 2               #       二维
  assert dist_mat.size(0) == dist_mat.size(1)    #32=32
  N = dist_mat.size(0)
  # shape [N, N]
  is_pos = labels.expand(N, N).eq(labels.expand(N, N).t())  #正样本掩码mask  相等的位置置1
  is_neg = labels.expand(N, N).ne(labels.expand(N, N).t())   #不等的位置置1
  # both `dist_an` and `relative_n_inds` with shape [N, 1]
  dist_ap, relative_p_inds = torch.max(dist_mat[is_pos].contiguous().view(N, -1), 1, keepdim=True)  #选择距离最大的正样本对32*1
  # contigious 用于将正样本区的距离拉成一维连续向量128,  view(n,-1)  32*4
  dist_an, relative_n_inds = torch.min(dist_mat[is_neg].contiguous().view(N, -1), 1, keepdim=True)  #选择距离最小的负样本对 32*1
  #返回距离，相对序号                                         896,  view(n,1) 32*28
  # shape [N]
  dist_ap = dist_ap.squeeze(1)  #shape（n）删除第二维度
  dist_an = dist_an.squeeze(1)  #shape（n）
  if return_inds:
    # shape [N, N]
    ind = (labels.new().resize_as_(labels).copy_(torch.arange(0, N).long()).unsqueeze( 0).expand(N, N))  #32*32（0-31）
    # shape [N, 1]
    p_inds = torch.gather(ind[is_pos].contiguous().view(N, -1), 1, relative_p_inds.data)  #矩阵中正样本的位序
    n_inds = torch.gather(ind[is_neg].contiguous().view(N, -1), 1, relative_n_inds.data)
    # shape [N]
    p_inds = p_inds.squeeze(1)
    n_inds = n_inds.squeeze(1)
    return dist_ap, dist_an, p_inds, n_inds

  return dist_ap, dist_an


def batch_local_dist(x, y):    #计算n张图片的最短局部距离
  """x:  shape [N, m, d]  n张图片的local feature 32*8*128       y: shape [N, n, d]  32*8*128  n张图片的positive /negative feature
  Returns:  dist: shape [N]    最终n（32）张图片的local距离  """
  assert len(x.size()) == 3  #3维
  assert len(y.size()) == 3
  assert x.size(0) == y.size(0)
  assert x.size(-1) == y.size(-1)

  # shape [N, m, n]
  dist_mat = batch_euclidean_dist(x, y)     #得到n个local part*local part(32*8*8)的距离方阵
  dist_mat = (torch.exp(dist_mat) - 1.) / (torch.exp(dist_mat) + 1.)  #归一化（0-1） ，训练稳定
  dist = shortest_dist(dist_mat.permute(1, 2, 0))   #n*local part*local part-->local part*local part*n通道置换为8*8*32 计算32个局部特征的距离
  return dist  #shape[n]
















if __name__ == '__main__':
    x = torch.randn(32,2048)
    y = torch.randn(32,2048)
    dist_mat = euclidean_dist(x,y)
    dist_ap, dist_an, p_inds, n_inds = hard_example_mining(dist_mat,return_inds=True)
    from IPython import embed
    embed()