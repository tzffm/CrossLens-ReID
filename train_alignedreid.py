from __future__ import absolute_import
import sys
import time
import datetime
import argparse
import os.path as osp
import numpy as np
import os
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
from torch.optim import lr_scheduler
import re

import models
from util.losses import CrossEntropyLoss, DeepSupervision, CrossEntropyLabelSmooth, TripletLossAlignedReID
from util import data_manager
from util import transforms as T
from util.dataset_loader import ImageDataset
from util.utils import AverageMeter, Logger, save_checkpoint
from util.eval_metrics import evaluate
from util.optimizers import init_optim
from util.samplers import RandomIdentitySampler
from IPython import embed


parser = argparse.ArgumentParser(description='Train AlignedReID with cross entropy loss and triplet hard loss')


# 参数设置
parser.add_argument('--root', type=str, default=osp.abspath(osp.join(osp.dirname(__file__), os.pardir)), help="root path to data directory")
parser.add_argument('-d', '--dataset', type=str, default='market1501',choices=data_manager.get_names())
parser.add_argument('-j', '--workers', default=0, type=int,help="number of data loading workers (default: 0)")
parser.add_argument('--height', type=int, default=256, help="height of an image (default: 256)")
parser.add_argument('--width', type=int, default=128,help="width of an image (default: 128)")
parser.add_argument('--split-id', type=int, default=0, help="split index")#若触发 split-id为true   默认为false

# Optimization options

parser.add_argument('--optim', type=str, default='adam', help="optimization algorithm (see optimizers.py)")#动量+adagrad结合
parser.add_argument('--max-epoch', default=300, type=int,help="maximum epochs to run")
parser.add_argument('--start-epoch', default=0, type=int,help="manual epoch number (useful on restarts)")
parser.add_argument('--train-batch', default=32, type=int,help="train batch size")
parser.add_argument('--test-batch', default=32, type=int, help="test batch size")
parser.add_argument('--lr', '--learning-rate', default=0.0002, type=float,help="initial learning rate") #初始学习率
parser.add_argument('--stepsize', default=150, type=int,help="stepsize to decay learning rate (>0 means this is enabled)") #学习率，多少个epoch下降一次
parser.add_argument('--gamma', default=0.1, type=float,help="learning rate decay")#学习率每次下降0.1
parser.add_argument('--weight-decay', default=5e-04, type=float,help="weight decay (default: 5e-04)") #正则化参数 ，模型复杂度成为loss一部分，防止过拟合
# triplet hard loss
parser.add_argument('--margin', type=float, default=0.3, help="margin for triplet loss")  #正负样本对之间的距离
parser.add_argument('--num-instances', type=int, default=4,help="number of instances per identity") #每个pid挑选4张图片
parser.add_argument('--htri-only', action='store_true', default=False, help="if this is True, only htri loss is used in training") #只用Triplehardloss

# Architecture
parser.add_argument('-a', '--arch', type=str, default='resnet50', choices=models.get_names())  #模型
# Miscs
parser.add_argument('--print-freq', type=int, default=10, help="print frequency")  #打印频率
parser.add_argument('--seed', type=int, default=1, help="manual seed")  #随机参数
parser.add_argument('--resume', type=str, default='log/best_model.pth.tar', metavar='PATH')   #恢复模型
# parser.add_argument('--evaluate', action='store_true', help="evaluation only")  # 默认 训练+测试模式
parser.add_argument('--evaluate', action='store_false', help="evaluation only")  #默认 测试模式
parser.add_argument('--eval-step', type=int, default=-1,help="run evaluation for every N epochs (set to -1 to test after training)")  #训练多少轮再测试
parser.add_argument('--start-eval', type=int, default=0, help="start to evaluate after specific epoch")#从特定epoch后开始测试
parser.add_argument('--save-dir', type=str, default='log') #存放log文件的路径
parser.add_argument('--use_cpu', action='store_true', help="use cpu")
parser.add_argument('--gpu-devices', default='0', type=str, help='gpu device ids for CUDA_VISIBLE_DEVICES') #默认0号gpu
args = parser.parse_args()

# Resolve runtime paths from the project root instead of the process working directory.
PROJECT_ROOT = osp.abspath(osp.join(osp.dirname(__file__), os.pardir))
REID_ROOT = osp.abspath(osp.dirname(__file__))
args.resume = osp.abspath(args.resume)
if args.resume == osp.abspath("log/best_model.pth.tar"):
    candidate_resume = osp.join(REID_ROOT, "front", "log", "best_model.pth.tar")
    if osp.isfile(candidate_resume):
        args.resume = candidate_resume
args.save_dir = osp.abspath(args.save_dir)

# The feature extractor and gallery are immutable during a web session. Keep
# them in memory so a request does not reload a 100MB checkpoint and encode
# 15k gallery images again. This also makes the result path deterministic.
_SEARCH_CONTEXT = None

def main(path):
    use_gpu = torch.cuda.is_available()
    if args.use_cpu: use_gpu = False
    pin_memory = True if use_gpu else False #cpu与gpu共用一个指针，节约显存

    if not args.evaluate:
        sys.stdout = Logger(osp.join(args.save_dir, 'log_train.txt'))
    else:
        sys.stdout = Logger(osp.join(args.save_dir, 'log_test.txt'))
    print("==========\nArgs:{}\n==========".format(args))

    if use_gpu:
        print("Currently using GPU {}".format(args.gpu_devices))
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_devices
        cudnn.benchmark = True  #加速
        torch.cuda.manual_seed_all(args.seed)  #随机种子，保证每次运行结果可以稳定复现
    else:
        print("Currently using CPU (GPU is highly recommended)")

    print("Initializing dataset {}".format(args.dataset))
    dataset = data_manager.init_img_dataset(root=args.root, name=args.dataset, split_id=args.split_id)

    #market1501实例

    # data augmentation
    transform_train = T.Compose([
        T.Random2DTranslation(args.height, args.width),#随机裁剪
        T.RandomHorizontalFlip(), #水平翻转
        T.ToTensor(),#转换为tensor
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),#归一化
    ])

    transform_test = T.Compose([
        T.Resize((args.height, args.width)), #改变大小
        T.ToTensor(),#转换为tensor
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), #归一化
    ])

    trainloader = DataLoader(             #     train                                         3004/32=93个batchsize
        ImageDataset(dataset.train, transform=transform_train),
        sampler=RandomIdentitySampler(dataset.train, num_instances=args.num_instances),  #751*4=3004  751个pid，每个pid选择4张图片
        batch_size=args.train_batch, num_workers=args.workers,
        pin_memory=pin_memory, drop_last=True,  #多余的不训练，训练时保持稳定，保证batchsize不变
    )

    queryloader = DataLoader(
        ImageDataset(dataset.query, transform=transform_test),                                  #query
        batch_size=args.test_batch, shuffle=False, num_workers=args.workers,
        pin_memory=pin_memory, drop_last=False,
    )

    galleryloader = DataLoader(
        ImageDataset(dataset.gallery, transform=transform_test),                                  #gallery
        batch_size=args.test_batch, shuffle=False, num_workers=args.workers,
        pin_memory=pin_memory, drop_last=False,
    )

    print("Initializing model: {}".format(args.arch))
    model = models.init_model(name=args.arch, num_classes=dataset.num_train_pids, loss={'softmax','metric'}, aligned =True, use_gpu=use_gpu) #初始化模型resnet50
    print("Model size: {:.5f}M".format(sum(p.numel() for p in model.parameters())/1000000.0))  #模型大小
    # if args.labelsmooth:
    #     criterion_class = CrossEntropyLabelSmooth(num_classes=dataset.num_train_pids, use_gpu=use_gpu)
    # else:
    criterion_class = CrossEntropyLoss(use_gpu=use_gpu)  #交叉熵损失
    criterion_metric = TripletLossAlignedReID(margin=args.margin)  #三元组损失
    optimizer = init_optim(args.optim, model.parameters(), args.lr, args.weight_decay) #优化器adam  对整个网络更新

    if args.stepsize > 0:
        scheduler = lr_scheduler.StepLR(optimizer, step_size=args.stepsize, gamma=args.gamma)#学习率阶梯型衰减 150个epoch下降0.1
    start_epoch = args.start_epoch

    if use_gpu:  #并行库
        model = nn.DataParallel(model).cuda()

    if args.evaluate:
        print("Evaluate only")  #只测试
        if args.resume:  # 恢复模型
            print("Loading checkpoint from '{}'".format(args.resume))
            checkpoint = torch.load(args.resume)
            model.module.load_state_dict(checkpoint['state_dict'])  # 模型参数，字典  在通过并行库后需要改变 model.load_state_dict(checkpoint['state_dict'])
        indices=ttest(model, queryloader, galleryloader, use_gpu) # 经过距离排序的gallery索引距离矩阵
        list=[]
        m = re.findall(r'\-*\d+_c\d.*', path)    #从上传文件路径中提取出上传的文件名称'0001_c1s1_001051_00.jpg'
        for i in range(len(indices)):  #遍历上传文件所在的文件夹
            n=re.findall(r'\-*\d+_c\d.*',dataset.query[i][0])  #得到每张图片的文件名
            if n==m:   #在query文件夹中找到提交的检索图片  patch,pid,camera id
                for j in indices[i]:       #对应的gallery数据集中的图片
                    if dataset.query[i][2]==dataset.gallery[j][2]:continue#过滤掉相同摄像机拍摄的行人图片
                    list.append(dataset.gallery[j][0])  #将得到的文件路径添加到列表
        return list  #得到上传的query图片对于距离排序后的gallery图片的路径，按距离
        # test(model, queryloader, galleryloader, use_gpu)
        # return 0
    

    start_time = time.time()
    train_time = 0
    best_rank1 = 0.898  #-∞
    best_epoch = 0
    print("==> Start training")
    loss=[]
    for epoch in range(start_epoch, args.max_epoch):
        start_train_time = time.time()
        # embed()
        l=train(epoch, model, criterion_class, criterion_metric, optimizer, trainloader, use_gpu)  #训练
        loss.append(l)  #三种损失
        train_time += round(time.time() - start_train_time) #训练时间
        if args.stepsize > 0: scheduler.step()  #多少个epoch学习率衰减一次
                                                #多少个epoch训练后测试         训练到指定epoch                                   最大epoch
        if (epoch + 1) > args.start_eval and args.eval_step > 0 and (epoch + 1) % args.eval_step == 0 or (epoch + 1) == args.max_epoch:
            print("==> Test")                                                                   #测试
            rank1 = test(model, queryloader, galleryloader, use_gpu)
            is_best = rank1 > best_rank1
            if is_best:
                best_rank1 = rank1
                best_epoch = epoch + 1

            if use_gpu:
                state_dict = model.module.state_dict()
            else:
                state_dict = model.state_dict()
            save_checkpoint({                                                                  #保存模型
                'state_dict': state_dict,
                'rank1': rank1,
                'epoch': epoch,
            }, is_best, osp.join(args.save_dir, 'checkpoint_ep' + str(epoch + 1) + '.pth.tar'))
    print('loss', loss)
    print("==> Best Rank-1 {:.1%}, achieved at epoch {}".format(best_rank1, best_epoch))
    elapsed = round(time.time() - start_time)
    elapsed = str(datetime.timedelta(seconds=elapsed))                                      #训练时间+测试时间
    train_time = str(datetime.timedelta(seconds=train_time))                                #训练时间
    print("Finished. Total elapsed time (h:m:s): {}. Training time (h:m:s): {}.".format(elapsed, train_time))




def ttest(model, queryloader, galleryloader, use_gpu, ranks=[i for i in range(1,21)]):  #测试一张图片 ranking
    model.eval()  #模型进入测试模式
    with torch.no_grad():  #不更新梯度
        qf = []
        for batch_idx, (imgs, pids, camids) in enumerate(queryloader):  #上传图片
            if use_gpu: imgs = imgs.cuda()
            features, local_features = model(imgs)  # 全局特征b*c torch.Size([1, 2048]),        局部特征b*c*hlf torch.Size([1, 2048, 8])
            features = features.data.cpu()                #数据放到cpu
            qf.append(features)
        qf = torch.cat(qf, 0)         #拼接
        print("Extracted features for query set, obtained {}-by-{} matrix".format(qf.size(0), qf.size(1)))  #3368*2048
        gf = []
        for batch_idx, (imgs, pids, camids) in enumerate(galleryloader): #用于测试的被检索数据集
            if use_gpu: imgs = imgs.cuda()
            features, local_features = model(imgs) # 分别提取全局特征和局部特征
            features = features.data.cpu()
            gf.append(features)
        gf = torch.cat(gf, 0)  #按维数0进行拼接，竖着拼接
        print("Extracted features for gallery set, obtained {}-by-{} matrix".format(gf.size(0), gf.size(1)))  #15913*2048


    # feature normlization特征归一化
    qf = 1. * qf / (torch.norm(qf, 2, dim = -1, keepdim=True).expand_as(qf) + 1e-12)  #按1维度求2范数  f=f/||f ||2 消除特征尺度影响 让距离变成“角度相似度”
    gf = 1. * gf / (torch.norm(gf, 2, dim = -1, keepdim=True).expand_as(gf) + 1e-12)  #(15913,2048)
    m, n = qf.size(0), gf.size(0)
    distmat = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n) + torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t() #计算欧式距离矩阵q2+g2−2qgT
    distmat.addmm_( qf, gf.t(),beta=1,alpha=-2)
    distmat = distmat.numpy()
    indices = np.argsort(distmat, axis=1)  #按对每个query图片，对gallery由小到大排列，返回gallery的索引值。对每一个query的图片，将它与gallery图片的距离排序。
    return indices  #返回query图片的gallery索引矩阵


def _load_search_context():
    """Load the model and gallery embeddings once for the current process."""
    global _SEARCH_CONTEXT
    if _SEARCH_CONTEXT is not None:
        return _SEARCH_CONTEXT

    use_gpu = torch.cuda.is_available() and not args.use_cpu
    dataset = data_manager.init_img_dataset(root=args.root, name=args.dataset, split_id=args.split_id)
    transform_test = T.Compose([
        T.Resize((args.height, args.width)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    model = models.init_model(
        name=args.arch,
        num_classes=dataset.num_train_pids,
        loss={'softmax', 'metric'},
        aligned=True,
        use_gpu=use_gpu,
        pretrained=False,
    )
    if not osp.isfile(args.resume):
        raise FileNotFoundError("Model checkpoint not found: {}".format(args.resume))

    checkpoint = torch.load(args.resume, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    if state_dict and next(iter(state_dict)).startswith('module.'):
        state_dict = {key.replace('module.', '', 1): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    if use_gpu:
        model = model.cuda()
    model.eval()

    galleryloader = DataLoader(
        ImageDataset(dataset.gallery, transform=transform_test),
        batch_size=args.test_batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=use_gpu,
        drop_last=False,
    )
    gallery_features = []
    with torch.no_grad():
        for gallery_images, _, _ in galleryloader:
            if use_gpu:
                gallery_images = gallery_images.cuda()
            features, _ = model(gallery_images)
            gallery_features.append(features.data.cpu())
    gallery_features = torch.cat(gallery_features, 0)
    gallery_features = gallery_features / (torch.norm(gallery_features, 2, dim=-1, keepdim=True) + 1e-12)

    _SEARCH_CONTEXT = {
        'model': model,
        'dataset': dataset,
        'transform': transform_test,
        'gallery_features': gallery_features,
        'use_gpu': use_gpu,
    }
    return _SEARCH_CONTEXT


def search_image_with_scores(path):
    """Rank gallery images and return auditable distance evidence."""
    context = _load_search_context()
    model = context['model']
    transform_test = context['transform']
    dataset = context['dataset']
    use_gpu = context['use_gpu']

    image = Image.open(path).convert('RGB')
    query_tensor = transform_test(image).unsqueeze(0)
    if use_gpu:
        query_tensor = query_tensor.cuda()

    with torch.no_grad():
        query_features, _ = model(query_tensor)
        query_features = query_features.data.cpu()
    query_features = query_features / (torch.norm(query_features, 2, dim=-1, keepdim=True) + 1e-12)

    # Normalized features make cosine distance and squared Euclidean distance
    # equivalent for ranking. Keep the distance, not a fake probability.
    distances = 1 - torch.mm(query_features, context['gallery_features'].t())[0]
    indices = torch.argsort(distances).numpy()
    query_match = re.search(r"_c(\d+)", osp.basename(path))
    query_camera = int(query_match.group(1)) - 1 if query_match else None

    ranked = []
    for index in indices:
        gallery_path, _, camid = dataset.gallery[int(index)]
        if query_camera is not None and camid == query_camera:
            continue
        ranked.append({
            'path': gallery_path,
            'distance': round(float(distances[int(index)]), 6),
            'camera_id': camid + 1,
        })
    return ranked


def search_image(path):
    """Backward-compatible path-only API."""
    return [item['path'] for item in search_image_with_scores(path)]



def train(epoch, model, criterion_class, criterion_metric, optimizer, trainloader, use_gpu):
    model.train()
    losses = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()
    xent_losses = AverageMeter()
    global_losses = AverageMeter()
    local_losses = AverageMeter()

    end = time.time()
    for batch_idx, (imgs, pids, _) in enumerate(trainloader):  #93个batch  每个batch32张图片 按shuffle过的pid排序，每个pid有4个图片[110,110,110,110,8,8,8,8……]
        if use_gpu:
            imgs, pids = imgs.cuda(), pids.cuda()                   #数据放到gpu
        data_time.update(time.time() - end)                      #读数据时间
        outputs, features, local_features = model(imgs)       #前传torch.Size([32, 751])  ([32, 2048]) ([32, 128, 8])
        if args.htri_only:  #只计算度量损失
            # if isinstance(features, tuple):
            #     global_loss, local_loss = DeepSupervision(criterion_metric, features, pids, local_features)
            # else:
            global_loss, local_loss = criterion_metric(features, pids, local_features)
        else:
            # if isinstance(outputs, tuple):
            #     xent_loss = DeepSupervision(criterion_class, outputs, pids)
            # else:
            xent_loss = criterion_class(outputs, pids) #交叉熵损失
            #
            # if isinstance(features, tuple):
            #     global_loss, local_loss = DeepSupervision(criterion_metric, features, pids, local_features)
            # else:
            global_loss, local_loss = criterion_metric(features, pids, local_features)  #三元组损失
        loss = xent_loss + global_loss + local_loss                                         #损失和
        optimizer.zero_grad()                            #优化器梯度清零
        loss.backward()                                  #梯度反向传播
        optimizer.step()                                     #梯度更新
        batch_time.update(time.time() - end)                  #训练一批数据时间
        end = time.time()                                       #重置时间
        losses.update(loss.item(), pids.size(0))                # 更新loss loss值  32
        xent_losses.update(xent_loss.item(), pids.size(0))      #交叉熵损失
        global_losses.update(global_loss.item(), pids.size(0))  #全局三元组损失
        local_losses.update(local_loss.item(), pids.size(0))   #局部三元组损失

        if (batch_idx+1) % args.print_freq == 0:
            print('Epoch: [{0}][{1}/{2}]\t'
                  'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'CLoss {xent_loss.val:.4f} ({xent_loss.avg:.4f})\t'
                  'GLoss {global_loss.val:.4f} ({global_loss.avg:.4f})\t'
                  'LLoss {local_loss.val:.4f} ({local_loss.avg:.4f})\t'.format(
                   epoch+1, batch_idx+1, len(trainloader), batch_time=batch_time,data_time=data_time,
                   loss=losses,xent_loss=xent_losses, global_loss=global_losses, local_loss = local_losses))
    l=[]
    l.extend([losses.avg,xent_losses.avg,global_losses.avg,local_losses.avg])
    return l

# def test(model, queryloader, galleryloader, use_gpu, ranks=[1, 5, 10, 20]):
def test(model, queryloader, galleryloader, use_gpu, ranks=[i for i in range(1,21)]):
    batch_time = AverageMeter()
    model.eval()  #测试模式
    with torch.no_grad():  #不更新梯度
        qf, q_pids, q_camids, lqf = [], [], [], []
        for batch_idx, (imgs, pids, camids) in enumerate(queryloader):  #3368/32=105.25-->106
            if use_gpu: imgs = imgs.cuda()
            end = time.time()
            features, local_features = model(imgs)  #   torch.Size([32, 2048]),        lf torch.Size([32, 2048, 8])
            batch_time.update(time.time() - end)         #前传时间
            features = features.data.cpu()                #数据放到cpu
            qf.append(features)  #query数据集中的特征向量
            q_pids.extend(pids)   #行人id
            q_camids.extend(camids)  #cameara id
        qf = torch.cat(qf, 0)         #按维数0进行拼接，竖着拼接
        q_pids = np.asarray(q_pids)   #转换为列表
        q_camids = np.asarray(q_camids)
        print("Extracted features for query set, obtained {}-by-{} matrix".format(qf.size(0), qf.size(1)))  #3368*2048
        gf, g_pids, g_camids, lgf = [], [], [], []
        end = time.time()
        for batch_idx, (imgs, pids, camids) in enumerate(galleryloader):
            if use_gpu: imgs = imgs.cuda()
            end = time.time()
            features, local_features = model(imgs)
            batch_time.update(time.time() - end)
            features = features.data.cpu()
            gf.append(features)
            g_pids.extend(pids)
            g_camids.extend(camids)
        gf = torch.cat(gf, 0)
        g_pids = np.asarray(g_pids)
        g_camids = np.asarray(g_camids)
        print("Extracted features for gallery set, obtained {}-by-{} matrix".format(gf.size(0), gf.size(1)))  #15913*2048

    print("==> BatchTime(s)/BatchSize(img): {:.3f}/{}".format(batch_time.avg, args.test_batch))
    # feature normlization
    qf = 1. * qf / (torch.norm(qf, 2, dim = -1, keepdim=True).expand_as(qf) + 1e-12)  #按1维度求2范数
    gf = 1. * gf / (torch.norm(gf, 2, dim = -1, keepdim=True).expand_as(gf) + 1e-12)  #(15913,2048)
    m, n = qf.size(0), gf.size(0)
    distmat = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n) + torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    distmat.addmm_( qf, gf.t(),beta=1,alpha=-2)
    distmat = distmat.numpy()                       #query与gallery图片的距离矩阵 3368*15913
    print("Computing CMC and mAP")
    cmc, mAP = evaluate(distmat, q_pids, g_pids, q_camids, g_camids)
    print("Results ----------")
    print("mAP: {:.1%}".format(mAP))
    print("CMC curve")
    for r in ranks:
        print("Rank-{:<3}: {:.1%}".format(r, cmc[r - 1]))
    print("------------------")
    print('cmc',list(cmc))
    return cmc[0]


if __name__ == '__main__':
    main(path='')















