# -*- coding:utf-8 -*-

import argparse
import math
from math import pi
from torch import nn
from torch.utils import data
from tqdm import tqdm
import numpy as np
import pandas as pd
import os
import time
from scipy.io import loadmat

import random
import metrics
from dataset import *
from model import *
from model3 import HSI_MSI_Data2, load_mat_file, extract_hsi_data, close_mat_data, reconstruction, MyarcLoss
from my_net import UDoubleTransformerCP3
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

parser = argparse.ArgumentParser(description="Spectral Recovery Toolbox")
parser.add_argument("--dataset", type=str, default='icvl', help='train dataset name')
parser.add_argument("--train_data_path", type=str, default='/home/featurize/data/icvl/train', help='train data path for RGB/HSI_A')
parser.add_argument("--aux_data_path", type=str, default='/home/featurize/data/icvl/auxdata', help='auxiliary HSI_B path')
parser.add_argument("--val_data_path", type=str, default='/home/featurize/data/icvl/valida', help='val data path')
parser.add_argument("--test_data_path", type=str, default='/home/featurize/data/icvl/test', help='test data path')
parser.add_argument("--batch_size", type=int, default=32, help="batch size")
parser.add_argument("--epoch", type=int, default=200, help="number of epochs")
parser.add_argument("--init_lr", type=float, default=4e-4, help="initial learning rate")
parser.add_argument("--out_path", type=str, default='save_model', help='path log files')
parser.add_argument("--patch_size", type=int, default=64, help="patch size")
parser.add_argument("--stride", type=int, default=32, help="stride")
parser.add_argument("--gpu_id", type=str, default='0', help='gpu id')
opt = parser.parse_args()

os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id

# 创建保存文件夹
save_path = os.path.join(opt.out_path, opt.dataset)
os.makedirs(save_path, exist_ok=True)
save_path1 = os.path.join(save_path, 'rmse'); os.makedirs(save_path1, exist_ok=True)
save_path2 = os.path.join(save_path, 'sam'); os.makedirs(save_path2, exist_ok=True)
save_path3 = os.path.join(save_path, 'loss'); os.makedirs(save_path3, exist_ok=True)
save_path4 = os.path.join(save_path, 'psnr'); os.makedirs(save_path4, exist_ok=True)
print("文件夹创建完毕")

# 创建记录csv
pd.DataFrame(columns=['epoch','lr','train_loss','val_loss','val_rmse','val_psnr','val_sam']).to_csv(os.path.join(save_path,'val_result_record.csv'),index=False)
pd.DataFrame(columns=['epoch','lr','train_loss','test_loss','test_rmse','test_psnr','test_sam']).to_csv(os.path.join(save_path,'test_result_record.csv'),index=False)

def create_F2():
    F = [[0.02353544, 0.02918394, 0.03389103, 0.04048095, 0.0433052, 0.04707087,
          0.04940559, 0.04850183, 0.04518804, 0.03859812, 0.03155631, 0.02402497,
          0.01788693, 0.01223843, 0.00970037, 0.00658992, 0.00470709, 0.00282425,
          0.00235354, 0.00188283, 0.00169455, 0.00141589, 0.00094142, 0.00141213,
          0.00188283, 0.00282425, 0.00470709, 0.0056485, 0.00625101, 0.00625101,
          0.00625101],
         [0.00424014, 0.00376567, 0.00329873, 0.00329496, 0.00329496, 0.00376567,
          0.0056485, 0.01739739, 0.03200819, 0.04993278, 0.0593093, 0.06446827,
          0.06684064, 0.06919795, 0.06919795, 0.06823394, 0.06636993, 0.06356451,
          0.05790094, 0.05271938, 0.04189684, 0.03106678, 0.02447685, 0.01882835,
          0.01506268, 0.01317984, 0.01317984, 0.01430955, 0.01694551, 0.0216526,
          0.02495133],
         [0.00470709, 0.00424014, 0.00329873, 0.00235354, 0.00188283, 0.00164936,
          0.00143095, 0.00143095, 0.00164936, 0.00188283, 0.00235354, 0.00282425,
          0.00376567, 0.00470709, 0.00424014, 0.00329873, 0.00329873, 0.01084513,
          0.03483245, 0.06166661, 0.07390504, 0.0753134, 0.07410838, 0.07388244,
          0.07343056, 0.07248915, 0.07108078, 0.06853519, 0.06307497, 0.0593093,
          0.0593093]]
    return F

R = create_F2()
R2 = torch.Tensor(R).cuda()
R_inv = torch.Tensor(np.linalg.pinv(R))

LR = 1e-4
init_lr2 = 2e-4
init_lr1 = init_lr2/10

rmse_optimal = 10
sam_optimal = 15
val_loss_optimal = 1
psnr_optimal = 35
decay_power = 1.5

num = 30
max_iteration = math.ceil(((512 - opt.patch_size) // opt.stride + 1) ** 2 * num / opt.batch_size) * opt.epoch
warm_iter = math.floor(max_iteration / 40)
print("max_iteration:", max_iteration)

# ------------------- 数据集 -------------------
train_data = HSI_MSI_Data2(opt.train_data_path, R, opt.patch_size, opt.stride, num=30, aux_path=opt.aux_data_path)
train_loader = data.DataLoader(dataset=train_data, batch_size=opt.batch_size, shuffle=True)

val_files = sorted([f for f in os.listdir(opt.val_data_path) if f.endswith('.mat')])
test_files = sorted([f for f in os.listdir(opt.test_data_path) if f.endswith('.mat')])
print("数据切割完毕")

# ------------------- 模型 -------------------
cnn = UDoubleTransformerCP3(3, 64, 64, 32, 31, 4, 1, 3).cuda()
optimizer = torch.optim.Adam(cnn.parameters(), lr=LR, betas=(0.9,0.999), eps=1e-08, weight_decay=0)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max_iteration, eta_min=1e-6)

loss_func = nn.L1Loss().cuda()
loss1 = MyarcLoss().cuda()

# 模型参数初始化
for m in cnn.modules():
    if isinstance(m,(nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)

# ------------------- 验证函数（增加指标） -------------------
def validate(data_path, files, aux_data_path):
    cnn.eval()

    RMSE = AverageMeter()
    SAM = AverageMeter()
    PSNR = AverageMeter()
    ERGAS = AverageMeter()
    SSIM = AverageMeter()
    UIQI = AverageMeter()
    Q2N = AverageMeter()
    val_loss = AverageMeter()

    aux_hsi_b_files = sorted([f for f in os.listdir(aux_data_path) if f.endswith('.mat')])
    aux_hsi_b_patches = []

    for filename in aux_hsi_b_files:
        file_path = os.path.join(aux_data_path, filename)
        mat_data, data_format = load_mat_file(file_path)
        hsi_data = extract_hsi_data(mat_data, data_format, filename)
        if hsi_data is not None:
            # 假设 hsi_data 是 HxWxD，需要将其转换为 DxHxW
            if hsi_data.ndim == 3 and hsi_data.shape[0] > hsi_data.shape[2]: # HxWxD
                hsi_data = np.transpose(hsi_data, (2, 0, 1))
            
            # 从 HSI 数据中提取 patch
            for i in range(0, hsi_data.shape[1] - opt.patch_size + 1, opt.stride):
                for j in range(0, hsi_data.shape[2] - opt.patch_size + 1, opt.stride):
                    patch = hsi_data[:, i:i+opt.patch_size, j:j+opt.patch_size]
                    aux_hsi_b_patches.append(patch)
        close_mat_data(mat_data, data_format)

    if not aux_hsi_b_patches:
        print("警告: 未能从辅助验证路径加载任何 HSI_B 数据。将使用零张量作为辅助输入。")
        # 创建一个零张量作为备用辅助输入
        dummy_hsi_b_patch = np.zeros((opt.hsi_in_c, opt.patch_size, opt.patch_size), dtype=np.float32)
        aux_hsi_b_patches.append(dummy_hsi_b_patch)
    
    with torch.no_grad():
        for filename in files:
            file_path = os.path.join(data_path, filename)
            mat_data, data_format = load_mat_file(file_path)
            hsi = extract_hsi_data(mat_data, data_format, filename)
            if hsi is None:
                close_mat_data(mat_data, data_format)
                continue

            # 确保 hsi 的维度是 DxHxW
            if hsi.ndim == 3 and hsi.shape[0] > hsi.shape[2]: # HxWxD
                hsi = np.transpose(hsi, (2, 0, 1))
            
            hsi = hsi.astype(np.float32)
            hsi = hsi / (hsi.max() + 1e-6)

            MSI = np.tensordot(R, hsi, axes=([1],[0]))

            msi = torch.Tensor(np.expand_dims(MSI,0)).cuda()
            hsi_tensor = torch.Tensor(np.expand_dims(hsi,0)).cuda()

            # 随机选择一个辅助 HSI_B patch
            hsi_b_patch = random.choice(aux_hsi_b_patches)
            hsi_b_patch = torch.Tensor(np.expand_dims(hsi_b_patch, 0)).cuda()

            prediction = reconstruction(cnn, R2, R_inv, msi, opt.patch_size, 32, hsi_b_patch)
            loss = loss_func(prediction.unsqueeze(0), hsi_tensor)
            val_loss.update(loss.item())

            prediction = torch.clamp(prediction,0,1)

            Fuse = prediction.cpu().numpy().squeeze()
            GT = hsi_tensor.cpu().numpy().squeeze()

            rmse, psnr = metrics.rmse1(Fuse, GT)
            RMSE.update(rmse)
            PSNR.update(psnr)

            sam = loss1(prediction, hsi_tensor.squeeze()) * 180 / pi
            SAM.update(sam.item())

            # ===== 新增指标 =====
            ERGAS.update(metrics.ergas(Fuse, GT))
            SSIM.update(metrics.ssim(Fuse, GT))
            UIQI.update(metrics.uiqi(Fuse, GT))
            Q2N.update(metrics.Q2n(Fuse, GT))

    return {
        'loss': val_loss.avg,
        'RMSE': RMSE.avg,
        'PSNR': PSNR.avg,
        'SAM': SAM.avg,
        'ERGAS': ERGAS.avg,
        'SSIM': SSIM.avg,
        'UIQI': UIQI.avg,
        'Q2n': Q2N.avg
    }

# ------------------- 训练循环（每50轮验证一次） -------------------
step = 0
for epoch in range(opt.epoch):
    time1 = time.time()
    cnn.train()

    tbar = tqdm(train_loader, ncols=100)
    train_loss = AverageMeter()

    for epoch_step, (hsi_a, rgb_a, hsi_b) in enumerate(tbar):

        # 更新学习率
        # warm_lr_scheduler(
        #    optimizer, init_lr1, init_lr2, warm_iter, step,
        #    lr_decay_iter=1, max_iter=max_iteration, power=decay_power
        #)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_iteration, eta_min=1e-6
        )
        step += 1

        lr = optimizer.param_groups[0]['lr']

        # 前向传播
        output = cnn(rgb_a.float().cuda(), hsi_b.float().cuda())

        # 计算损失
        loss = loss_func(output, hsi_a.float().cuda())

        train_loss.update(loss.item())

        optimizer.zero_grad()
        loss.backward()

        # 防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(cnn.parameters(), 5)

        optimizer.step()
        scheduler.step()

        tbar.set_description(
            f'epoch:{epoch+1} lr:{lr:.8f} loss:{train_loss.avg:.8f}'
        )

    # ------------------- 每50轮进行一次验证 -------------------
    if (epoch + 1) % 50 == 0:
        print("\n开始验证...")

        metrics_val = validate(opt.val_data_path, val_files, opt.aux_data_path)

        # 保存模型
        if metrics_val['loss'] < val_loss_optimal:
            val_loss_optimal = metrics_val['loss']
            save_checkpoint(save_path3, epoch+1, step, cnn, optimizer)

        if metrics_val['SAM'] < sam_optimal:
            sam_optimal = metrics_val['SAM']
            save_checkpoint(save_path2, epoch+1, step, cnn, optimizer)

        if metrics_val['RMSE'] < rmse_optimal:
            rmse_optimal = metrics_val['RMSE']
            save_checkpoint(save_path1, epoch+1, step, cnn, optimizer)

        if metrics_val['PSNR'] > psnr_optimal:
            psnr_optimal = metrics_val['PSNR']
            save_checkpoint(save_path4, epoch+1, step, cnn, optimizer)

        # 保存CSV
        val_list = [
            epoch+1, lr, train_loss.avg,
            metrics_val['loss'],
            metrics_val['RMSE'],
            metrics_val['PSNR'],
            metrics_val['SAM'],
            metrics_val['ERGAS'],
            metrics_val['SSIM'],
            metrics_val['UIQI'],
            metrics_val['Q2n']
        ]

        pd.DataFrame([val_list]).to_csv(
            os.path.join(save_path, 'val_result_record.csv'),
            mode='a', header=False, index=False
        )

        print(
            f"\nEpoch:{epoch+1}"
            f"\ntrain_loss:{train_loss.avg:.6f}"
            f"\nval_loss:{metrics_val['loss']:.6f}"
            f"\nRMSE:{metrics_val['RMSE']:.6f}"
            f"\nPSNR:{metrics_val['PSNR']:.6f}"
            f"\nSAM:{metrics_val['SAM']:.6f}"
            f"\nERGAS:{metrics_val['ERGAS']:.6f}"
            f"\nSSIM:{metrics_val['SSIM']:.6f}"
            f"\nUIQI:{metrics_val['UIQI']:.6f}"
            f"\nQ2n:{metrics_val['Q2n']:.6f}"
        )
