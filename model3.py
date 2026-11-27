# -*- coding: utf-8 -*-
"""
Created on Sun Sep 20 20:32:24 2020

@author: Dian
"""
import math
import matplotlib.pyplot as plt
from scipy import signal
import numpy as np
from scipy import misc
import cv2
import scipy.io as sio
from scipy.io import loadmat
import sys
from matplotlib.pyplot import *
# from numpy import *
import numpy as np
from torch.nn import functional as F
from torch import nn
import torch
import os
import builtins
import torch.utils.data as data
import metrics
import hdf5storage
import h5py
import builtins
import random


def reconstruction(net2, R, R_inv, MSI, training_size, stride, HSI_B_patch):
    # 重建高光谱图像的函数
    index_matrix = torch.zeros((R.shape[1], MSI.shape[2], MSI.shape[3])).cuda()
    abundance_t = torch.zeros((R.shape[1], MSI.shape[2], MSI.shape[3])).cuda()
    a = []
    for j in range(0, MSI.shape[2] - training_size + 1, stride):
        a.append(j)
    a.append(MSI.shape[2] - training_size)
    b = []
    for j in range(0, MSI.shape[3] - training_size + 1, stride):
        b.append(j)
    b.append(MSI.shape[3] - training_size)
    for j in a:
        for k in b:
            temp_hrms = MSI[:, :, j:j + training_size, k:k + training_size]
            with torch.no_grad():
                HSI = net2(temp_hrms, HSI_B_patch)
                HSI = HSI.squeeze()
                HSI = torch.clamp(HSI, 0, 1)
                abundance_t[:, j:j + training_size, k:k + training_size] = abundance_t[:, j:j + training_size,
                                                                           k:k + training_size] + HSI
                index_matrix[:, j:j + training_size, k:k + training_size] = 1 + index_matrix[:, j:j + training_size,
                                                                                k:k + training_size]

    HSI_recon = abundance_t / index_matrix
    return HSI_recon


def create_F():
    # 创建滤波器矩阵F
    F = np.array(
        [[2.0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 6, 11, 17, 21, 22, 21, 20, 20, 19, 19, 18, 18, 17, 17],
         [1, 1, 1, 1, 1, 1, 2, 4, 6, 8, 11, 16, 19, 21, 20, 18, 16, 14, 11, 7, 5, 3, 2, 2, 1, 1, 2, 2, 2, 2, 2],
         [7, 10, 15, 19, 25, 29, 30, 29, 27, 22, 16, 9, 2, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
    for band in range(3):
        div = np.sum(F[band][:])
        for i in range(31):
            F[band][i] = F[band][i] / div;
    return F


def generate_R(num_bands):
    """
    自动生成 3 x num_bands 的光谱响应矩阵 R，模拟可见光RGB响应
    参数:
        num_bands: HSI 光谱通道数
    返回:
        R: numpy array, shape [3, num_bands]
    """
    x = np.linspace(0, 1, num_bands)
    R = np.zeros((3, num_bands), dtype=np.float32)

    # 红色通道偏向长波
    R[0, :] = np.exp(-((x - 0.7) ** 2) / 0.02)
    # 绿色通道偏中波
    R[1, :] = np.exp(-((x - 0.5) ** 2) / 0.02)
    # 蓝色通道偏短波
    R[2, :] = np.exp(-((x - 0.3) ** 2) / 0.02)

    # 归一化到 [0,1]
    R /= R.max(axis=1, keepdims=True)
    return R


# ------------------ 辅助函数 ------------------
def is_mat_v73(file_path):
    """检查mat文件是否是v7.3格式"""
    try:
        with open(file_path, 'rb') as f:
            # 读取文件头，v7.3文件通常以"MATLAB 7.3"开头
            # 或者可以通过检查特定字节来判断
            header = f.read(512) # 读取足够的字节来检查
            if b'HDF5' in header: # HDF5是v7.3文件底层格式
                return True
    except Exception:
        pass
    return False

def load_mat_file(file_path):
    """通用加载mat文件，返回数据和格式类型"""
    if file_path.endswith('.mat'):
        if is_mat_v73(file_path):
            try:
                # 使用h5py加载v7.3文件
                mat_data = h5py.File(file_path, 'r')
                return mat_data, 'h5py'
            except Exception as e:
                print(f"尝试使用h5py加载 {file_path} 失败: {e}")
                # 如果h5py失败，尝试hdf5storage
                try:
                    mat_data = hdf5storage.loadmat(file_path)
                    return mat_data, 'hdf5storage'
                except Exception as e_hdf5:
                    print(f"尝试使用hdf5storage加载 {file_path} 失败: {e_hdf5}")
                    raise ValueError(f"无法加载v7.3 .mat文件 {file_path}，请确保文件未损坏且已安装h5py和hdf5storage。")
        else:
            # 使用scipy.io.loadmat加载旧版文件
            try:
                mat_data = loadmat(file_path)
                return mat_data, 'scipy'
            except Exception as e:
                print(f"尝试使用scipy.io.loadmat加载 {file_path} 失败: {e}")
                raise ValueError(f"无法加载旧版 .mat文件 {file_path}。")
    else:
        raise ValueError(f"无法识别的文件格式: {file_path}")


def extract_hsi_data(mat_data, data_format, filename):
    """从mat文件中提取HSI"""
    img = None
    # 针对PaviaU数据集的特定键
    if "PaviaU" in filename and "_gt" not in filename:
        specific_keys = ['paviaU']
    elif "PaviaU_gt" in filename:
        specific_keys = ['paviaU_gt']
    else:
        specific_keys = []

    # 优先尝试特定键
    if data_format == 'scipy':
        for key in specific_keys + ['HSI', 'hsi', 'ref', 'rad', 'cube', 'data', 'hyper', 'b']:
            if key in mat_data:
                img = mat_data[key]
                break
    elif data_format == 'h5py':
        for key in specific_keys + ['HSI', 'hsi', 'ref', 'rad', 'cube', 'data', 'hyper', 'b']:
            if key in mat_data:
                img = np.array(mat_data[key])
                break
    elif data_format == 'hdf5storage':
        for key in specific_keys + ['HSI', 'hsi', 'ref', 'rad', 'cube', 'data', 'hyper', 'b']:
            if key in mat_data:
                img = mat_data[key]
                break

    if img is None:
        print(f"文件 {filename} 中未找到HSI数据，尝试打印所有键: {mat_data.keys()}")
    return img


def close_mat_data(mat_data, data_format):
    """根据数据格式关闭mat文件"""
    if data_format == 'h5py':
        mat_data.close()


# ------------------ 数据集类 cave------------------
class HSI_MSI_Data1(data.Dataset):
    def __init__(self, path, R, patch_size, stride, num, aux_path=None):
        """
        path: 主数据集 HSI_A 文件夹
        aux_path: 辅助数据集 HSI_B 文件夹
        R: 光谱响应矩阵，用于生成 RGB_A
        patch_size: patch 大小
        stride: stride 步长
        num: 最大加载文件数量
        """
        self.patch_size = patch_size
        self.stride = stride
        self.R = R

        # ---------------- 主数据集 HSI_A + RGB_A ----------------
        imglist = sorted([f for f in os.listdir(path) if f.endswith('.mat')])
        self.hsi_a_patches = []
        self.rgb_a_patches = []

        processed_files = 0
        for i in range(min(num, len(imglist))):  # Python 内置 min
            file_path = os.path.join(path, imglist[i])
            try:
                mat_data, data_format = load_mat_file(file_path)
                img = extract_hsi_data(mat_data, data_format, imglist[i])
                if img is None:
                    close_mat_data(mat_data, data_format)
                    continue
                img = img.astype(np.float32) / img.max()
                if img.ndim != 3:
                    close_mat_data(mat_data, data_format)
                    continue
                hsi_a = np.transpose(img, (2, 0, 1))  # C,H,W
                rgb_a = np.tensordot(R, hsi_a, axes=([1], [0]))  # RGB_A

                H, W = hsi_a.shape[1], hsi_a.shape[2]
                for j in range(0, H - patch_size + 1, stride):
                    for k in range(0, W - patch_size + 1, stride):
                        self.hsi_a_patches.append(hsi_a[:, j:j + patch_size, k:k + patch_size])
                        self.rgb_a_patches.append(rgb_a[:, j:j + patch_size, k:k + patch_size])

                processed_files += 1
                close_mat_data(mat_data, data_format)
            except Exception as e:
                print(f"处理 {imglist[i]} 出错: {e}")
                continue

        print(f"生成 {processed_files} 个 HSI_A 文件patch，共 {len(self.hsi_a_patches)} 个patch")

        # ---------------- 辅助数据集 HSI_B ----------------
        self.hsi_b_patches = []
        if aux_path is not None:
            aux_list = sorted([f for f in os.listdir(aux_path) if f.endswith('.mat')])
            for i in range(min(num, len(aux_list))):
                file_path = os.path.join(aux_path, aux_list[i])
                try:
                    mat_data, data_format = load_mat_file(file_path)
                    img = extract_hsi_data(mat_data, data_format, aux_list[i])
                    if img is None:
                        close_mat_data(mat_data, data_format)
                        continue
                    img = img.astype(np.float32) / img.max()
                    if img.ndim != 3:
                        close_mat_data(mat_data, data_format)
                        continue
                    hsi_b = np.transpose(img, (2, 0, 1))

                    H, W = hsi_b.shape[1], hsi_b.shape[2]
                    for j in range(0, H - patch_size + 1, stride):
                        for k in range(0, W - patch_size + 1, stride):
                            self.hsi_b_patches.append(hsi_b[:, j:j + patch_size, k:k + patch_size])

                    close_mat_data(mat_data, data_format)
                except Exception as e:
                    print(f"处理辅助 {aux_list[i]} 出错: {e}")
                    continue

            print(f"生成辅助 HSI_B patch 共 {len(self.hsi_b_patches)} 个")

        if len(self.hsi_b_patches) == 0:
            raise ValueError("辅助 HSI_B 数据为空，请检查 aux_path")

    def __len__(self):
        return len(self.hsi_a_patches)

    def __getitem__(self, index):
        hsi_a = self.hsi_a_patches[index]
        rgb_a = self.rgb_a_patches[index]

        # 随机选择 HSI_B patch
        hsi_b = random.choice(self.hsi_b_patches)

        return torch.Tensor(hsi_a), torch.Tensor(rgb_a), torch.Tensor(hsi_b)


# ------------------ 数据集类 Harvard------------------
class HSI_MSI_Data2(data.Dataset):
    def __init__(self, path, R, patch_size, stride, num, aux_path=None):

        self.patch_size = patch_size
        self.stride = stride
        self.R = R

        # ---------------- 主数据集 HSI_A + RGB_A ----------------
        imglist = sorted([f for f in os.listdir(path) if f.endswith('.mat')])
        self.hsi_a_patches = []
        self.rgb_a_patches = []

        processed_files = 0
        for i in range(min(num, len(imglist))):  # Python 内置 min
            file_path = os.path.join(path, imglist[i])
            try:
                mat_data, data_format = load_mat_file(file_path)

                # ===== 自动读取 HSI =====
                img = None
                for key in ['HSI', 'hsi', 'ref', 'rad', 'cube', 'data']:
                    if key in mat_data:
                        img = mat_data[key]
                        break

                if img is None:
                    print(f"{imglist[i]} 无HSI数据, keys={mat_data.keys()}")
                    close_mat_data(mat_data, data_format)
                    continue

                img = np.asarray(img, dtype=np.float32)

                # ===== Harvard 维度修正 =====
                if img.ndim == 3 and img.shape[0] <= 50:
                    img = np.transpose(img, (1, 2, 0))  # (H,W,C)

                img = img / (img.max() + 1e-6)

                hsi_a = np.transpose(img, (2, 0, 1))  # C,H,W
                rgb_a = np.tensordot(R, hsi_a, axes=([1], [0]))  # RGB_A

                H, W = hsi_a.shape[1], hsi_a.shape[2]
                for j in range(0, H - patch_size + 1, stride):
                    for k in range(0, W - patch_size + 1, stride):
                        self.hsi_a_patches.append(hsi_a[:, j:j + patch_size, k:k + patch_size])
                        self.rgb_a_patches.append(rgb_a[:, j:j + patch_size, k:k + patch_size])

                processed_files += 1
                close_mat_data(mat_data, data_format)
            except Exception as e:
                print(f"处理 {imglist[i]} 出错: {e}")
                continue

        print(f"生成 {processed_files} 个 HSI_A 文件patch，共 {len(self.hsi_a_patches)} 个patch")

        # ---------------- 辅助数据集 HSI_B ----------------
        self.hsi_b_patches = []

        if aux_path is not None:

            aux_list = sorted([f for f in os.listdir(aux_path) if f.endswith('.mat')])

            for file in aux_list:

                file_path = os.path.join(aux_path, file)

                try:
                    mat_data, data_format = load_mat_file(file_path)

                    # ===== 自动找 HSI key =====
                    img = None
                    for key in ['HSI', 'hsi', 'rad', 'cube', 'data', 'ref']:
                        if key in mat_data:
                            img = mat_data[key]
                            break

                    if img is None:
                        close_mat_data(mat_data, data_format)
                        continue

                    img = np.asarray(img, dtype=np.float32)

                    # ===== 适配 Harvard =====
                    if img.ndim == 3 and img.shape[0] < img.shape[-1]:
                        img = np.transpose(img, (1, 2, 0))

                    img = img / (img.max() + 1e-6)

                    hsi_b = np.transpose(img, (2, 0, 1))

                    H, W = hsi_b.shape[1], hsi_b.shape[2]

                    for j in range(0, H - patch_size + 1, stride):
                        for k in range(0, W - patch_size + 1, stride):
                            self.hsi_b_patches.append(
                                hsi_b[:, j:j + patch_size, k:k + patch_size]
                            )

                    close_mat_data(mat_data, data_format)

                except Exception as e:
                    print(f"辅助数据 {file} 读取失败:", e)
                    continue

        print("HSI_B patches:", len(self.hsi_b_patches))

        if len(self.hsi_b_patches) == 0:
            raise ValueError("辅助 HSI_B 数据为空，请检查 aux_path 或 key")

    def __len__(self):
        return len(self.hsi_a_patches)

    def __getitem__(self, index):
        hsi_a = self.hsi_a_patches[index]
        rgb_a = self.rgb_a_patches[index]

        # 随机选择 HSI_B patch
        hsi_b = random.choice(self.hsi_b_patches)

        return torch.Tensor(hsi_a), torch.Tensor(rgb_a), torch.Tensor(hsi_b)


class HSI_MSI_Data3(data.Dataset):
    """
    支持固定辅助 HSI_B，读取 MATLAB v7.3 文件（HDF5 格式）
    """

    def __init__(self, path, R=None, training_size=None, patch_size=64, stride=32, num=30, aux_path=None):
        super().__init__()
        # 优先使用training_size参数，如果没有则使用patch_size
        self.patch_size = training_size if training_size is not None else patch_size
        self.stride = stride
        self.num_patch_per_file = num
        self.R = R  # 保留R参数，以兼容旧代码

        # 获取 HSI_A 文件
        self.files_hsi = sorted([f for f in os.listdir(path) if f.endswith('.mat')])
        self.path = path

        # 获取辅助 HSI_B 文件
        if aux_path is not None:
            self.files_aux = sorted([f for f in os.listdir(aux_path) if f.endswith('.mat')])
            self.aux_path = aux_path
            if len(self.files_aux) == 0:
                raise ValueError("辅助 HSI_B 数据为空，请检查 aux_path")
        else:
            self.files_aux = None

        self.patches = []
        self.load_patches()

    def load_hsi_mat(self, file_path, key=None):
        """读取 v7.3 MATLAB 文件"""
        try:
            with h5py.File(file_path, 'r') as f:
                # 尝试常见的键名
                if key is None:
                    possible_keys = ['cube', 'HSI', 'hsi', 'data', 'ref', 'hyper']
                    for k in possible_keys:
                        if k in f:
                            key = k
                            break
                    if key is None:
                        key = list(f.keys())[0]  # 如果没有找到常见键，使用第一个键

                data = np.array(f[key]).astype(np.float32)

                # 打印数据形状，帮助调试
                print(f"文件 {file_path} 的数据形状: {data.shape}")

                # 尝试不同的维度转换方式
                if data.ndim == 3:
                    # 尝试不同的维度顺序
                    if data.shape[0] < data.shape[1] and data.shape[0] < data.shape[2]:
                        # 假设是 (C,H,W) 格式
                        pass
                    elif data.shape[2] < data.shape[0] and data.shape[2] < data.shape[1]:
                        # 假设是 (H,W,C) 格式
                        data = np.transpose(data, (2, 0, 1))  # -> (C,H,W)
                    elif data.shape[1] < data.shape[0] and data.shape[1] < data.shape[2]:
                        # 假设是 (W,H,C) 格式
                        data = np.transpose(data, (2, 1, 0))  # -> (C,H,W)
                    else:
                        # 其他维度顺序，尝试保持原样
                        pass
                else:
                    print(f"文件 {file_path} 的数据维度不正确: {data.ndim}")
                    return None
            return data
        except Exception as e:
            print(f"读取 {file_path} 出错: {e}")
            # 尝试使用hdf5storage库读取
            try:
                import hdf5storage
                data = hdf5storage.loadmat(file_path)
                if key is None:
                    possible_keys = ['cube', 'HSI', 'hsi', 'data', 'ref', 'hyper']
                    for k in possible_keys:
                        if k in data:
                            key = k
                            break
                    if key is None:
                        key = list(data.keys())[0]  # 如果没有找到常见键，使用第一个键
                data = data[key].astype(np.float32)
                print(f"使用hdf5storage读取 {file_path} 的数据形状: {data.shape}")
                if data.ndim == 3:
                    # 尝试不同的维度顺序
                    if data.shape[0] < data.shape[1] and data.shape[0] < data.shape[2]:
                        # 假设是 (C,H,W) 格式
                        pass
                    elif data.shape[2] < data.shape[0] and data.shape[2] < data.shape[1]:
                        # 假设是 (H,W,C) 格式
                        data = np.transpose(data, (2, 0, 1))  # -> (C,H,W)
                    elif data.shape[1] < data.shape[0] and data.shape[1] < data.shape[2]:
                        # 假设是 (W,H,C) 格式
                        data = np.transpose(data, (2, 1, 0))  # -> (C,H,W)
                    else:
                        # 其他维度顺序，尝试保持原样
                        pass
                else:
                    print(f"文件 {file_path} 的数据维度不正确: {data.ndim}")
                    return None
                return data
            except Exception as e2:
                print(f"使用hdf5storage读取 {file_path} 也出错: {e2}")
                return None

    def load_patches(self):
        print(f"开始加载补丁，文件数量: {len(self.files_hsi)}")
        for idx, f in enumerate(self.files_hsi):
            hsi_path = os.path.join(self.path, f)
            hsi_data = self.load_hsi_mat(hsi_path)
            if hsi_data is None:
                continue

            # 对应辅助 HSI_B 文件
            if self.files_aux:
                aux_idx = idx % len(self.files_aux)  # 如果辅助文件少，循环使用
                aux_path = os.path.join(self.aux_path, self.files_aux[aux_idx])
                aux_data = self.load_hsi_mat(aux_path)
                if aux_data is None:
                    continue
            else:
                aux_data = np.zeros_like(hsi_data)

            # 裁剪 patch
            try:
                # 确保数据是 (C, H, W) 格式
                if hsi_data.ndim != 3:
                    print(f"文件 {f} 的数据维度不正确: {hsi_data.ndim}")
                    continue

                C, H, W = hsi_data.shape
                print(f"处理文件 {f}，形状: ({C}, {H}, {W})，patch_size: {self.patch_size}，stride: {self.stride}")

                # 检查是否能够裁剪出至少一个 patch
                if H < self.patch_size or W < self.patch_size:
                    print(f"文件 {f} 的尺寸太小，无法裁剪 patch")
                    continue

                # 裁剪 patch
                patch_count = 0
                for i in range(0, H - self.patch_size + 1, self.stride):
                    for j in range(0, W - self.patch_size + 1, self.stride):
                        hsi_patch = hsi_data[:, i:i + self.patch_size, j:j + self.patch_size]
                        aux_patch = aux_data[:, i:i + self.patch_size, j:j + self.patch_size]
                        self.patches.append((hsi_patch, aux_patch))
                        patch_count += 1

                print(f"文件 {f} 生成了 {patch_count} 个 patch")
            except Exception as e:
                print(f"处理文件 {f} 时出错: {e}")
                continue

        print(f"总共生成了 {len(self.patches)} 个 patch")
        if len(self.patches) == 0:
            print("警告: patch 数量为 0，请检查数据路径或文件格式")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        hsi_patch, aux_patch = self.patches[idx]
        hsi_patch = torch.from_numpy(hsi_patch)
        aux_patch = torch.from_numpy(aux_patch)
        # 假设 RGB_A 在训练时额外生成或单独传入
        rgb_patch = torch.mean(hsi_patch[:3], dim=0, keepdim=True).repeat(3, 1, 1)  # 简单取前三波段生成伪RGB
        return hsi_patch, rgb_patch, aux_patch


def dataacquire(path, R, training_size, stride, num):
    imglist = os.listdir(path)
    train_hrhs = []
    train_hrms = []
    for i in range(num):
        img = loadmat(path + imglist[i])
        img1 = img["ref"]
        img1 = img1 / img1.max()
        HRHSI = torch.Tensor(np.transpose(img1, (2, 0, 1)))
        MSI = torch.tensordot(torch.Tensor(R), HRHSI, dims=([1], [0]))
        HRHSI = HRHSI.numpy()
        MSI = MSI.numpy()
        for j in range(0, HRHSI.shape[1] - training_size + 1, stride):
            for k in range(0, HRHSI.shape[2] - training_size + 1, stride):
                temp_hrhs = HRHSI[:, j:j + training_size, k:k + training_size]
                temp_hrms = MSI[:, j:j + training_size, k:k + training_size]
                train_hrhs.append(temp_hrhs)
                train_hrms.append(temp_hrms)
    return train_hrhs, train_hrms


def poly_lr_scheduler(optimizer, init_lr, iteraion, lr_decay_iter=1, max_iter=100, power=0.9):
    if iteraion % lr_decay_iter or iteraion > max_iter:
        return optimizer

    lr = init_lr * (1 - iteraion / max_iter) ** power
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


def warm_lr_scheduler(optimizer, init_lr1, init_lr2, warm_iter, iteraion, lr_decay_iter, max_iter, power):
    if iteraion % lr_decay_iter or iteraion > max_iter:
        return optimizer
    if iteraion < warm_iter:
        lr = init_lr1 + iteraion / warm_iter * (init_lr2 - init_lr1)
    else:
        lr = init_lr2 * (1 - (iteraion - warm_iter) / (max_iter - warm_iter)) ** power
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


class Conv3x3(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, dilation=1):
        super(Conv3x3, self).__init__()
        reflect_padding = int(dilation * (kernel_size - 1) / 2)
        self.reflection_pad = nn.ReflectionPad2d(reflect_padding)
        self.conv2d = nn.Conv2d(in_dim, out_dim, kernel_size, stride, dilation=dilation, bias=False)

    def forward(self, x):
        out = self.reflection_pad(x)
        out = self.conv2d(out)
        return out


def create_F():
    F = np.array(
        [[2.0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 6, 11, 17, 21, 22, 21, 20, 20, 19, 19, 18, 18, 17, 17],
         [1, 1, 1, 1, 1, 1, 2, 4, 6, 8, 11, 16, 19, 21, 20, 18, 16, 14, 11, 7, 5, 3, 2, 2, 1, 1, 2, 2, 2, 2, 2],
         [7, 10, 15, 19, 25, 29, 30, 29, 27, 22, 16, 9, 2, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
    for band in range(3):
        div = np.sum(F[band][:])
        for i in range(31):
            F[band][i] = F[band][i] / div;
    return F


class LossTrainCSS(nn.Module):
    def __init__(self):
        super(LossTrainCSS, self).__init__()

    def forward(self, outputs, label):
        error = torch.abs(outputs - label) / (label + 1e-10)
        mrae = torch.mean(error)
        return mrae

    #
    #    def mrae_loss(self, outputs, label):
    #        error = torch.abs(outputs - label) / label
    #        mrae = torch.mean(error)
    #        return mrae

    def rgb_mrae_loss(self, outputs, label):
        error = torch.abs(outputs - label)
        mrae = torch.mean(error.view(-1))
        return mrae


class MyarcLoss(torch.nn.Module):
    def __init__(self):
        super(MyarcLoss, self).__init__()

    def forward(self, output, target):
        sum1 = output * target
        sum2 = torch.sum(sum1, dim=0) + 1e-10
        norm_abs1 = torch.sqrt(torch.sum(output * output, dim=0)) + 1e-10
        norm_abs2 = torch.sqrt(torch.sum(target * target, dim=0)) + 1e-10
        aa = sum2 / norm_abs1 / norm_abs2
        aa[aa < -1] = -1
        aa[aa > 1] = 1
        spectralmap = torch.acos(aa)
        return torch.mean(spectralmap)


class AWCA(nn.Module):
    def __init__(self, channel=31):
        super(AWCA, self).__init__()
        self.conv = nn.Conv2d(channel, 1, 1, bias=False)
        self.softmax = nn.Softmax(dim=2)
        self.fc = nn.Sequential(
            nn.Linear(channel, 1, bias=False),
            #            nn.PReLU(),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
            nn.Linear(1, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        input_x = x
        input_x = input_x.view(b, c, h * w).unsqueeze(1)

        mask = self.conv(x).view(b, 1, h * w)
        mask = self.softmax(mask).unsqueeze(-1)
        y = torch.matmul(input_x, mask).view(b, c)

        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class Projection_R(nn.Module):
    def __init__(self):
        super(Projection_R, self).__init__()

    def forward(self, R, MSI, mu, Y):
        RTR = torch.mm(torch.transpose(R, 1, 0), R)
        x = torch.tensordot(MSI, R, dims=([1], [0]))
        x = torch.Tensor.permute(x, (0, 3, 1, 2)) + mu * Y
        x = torch.tensordot(x, torch.inverse(RTR + mu * torch.eye(R.shape[1]).cuda()), dims=([1], [1]))
        x = torch.Tensor.permute(x, (0, 3, 1, 2))
        return x


class Spectral_Pro(nn.Module):
    def __init__(self, in_chanels, out_chanels):
        super(Spectral_Pro, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_chanels, out_chanels, 3, 1, 1, bias=True),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
            AWCA(out_chanels),
            nn.Conv2d(out_chanels, 31, 3, 1, 1, bias=True),
            #            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

    #       self.non_local=AWAN1.PSNL(31)
    #        self.down_relu=nn.LeakyReLU(negative_slope=0.2, inplace=False)
    def spectral_projection(self, R, MSI, mu, Y):
        RTR = torch.mm(torch.transpose(R, 1, 0), R)
        x = torch.tensordot(MSI, R, dims=([1], [0]))
        x = torch.Tensor.permute(x, (0, 3, 1, 2)) + mu * Y
        x = torch.tensordot(x, torch.inverse(RTR + mu * torch.eye(R.shape[1]).cuda()), dims=([1], [1]))
        x = torch.Tensor.permute(x, (0, 3, 1, 2))
        return x

    def forward(self, R, x, MSI, mu):
        x = self.conv1(x)
        #        x=self.non_local(x)
        x = self.spectral_projection(R, MSI, mu, x)
        return x


class CNN_BP_SE2(nn.Module):
    def __init__(self, mu, num=128):
        super(CNN_BP_SE2, self).__init__()
        self.mu = mu
        self.pro = Spectral_Pro(3, num)
        self.pro1 = Spectral_Pro(31, num)
        self.pro2 = Spectral_Pro(31, num)
        self.pro3 = Spectral_Pro(31, num)
        self.pro4 = Spectral_Pro(31, num)
        self.pro5 = Spectral_Pro(31, num)
        self.pro6 = Spectral_Pro(31, num)
        self.pro7 = Spectral_Pro(31, num)

    def forward(self, R, R_inv, MSI):
        mu = self.mu
        #        x=torch.tensordot(MSI, R_inv, dims=([1], [1]))
        #        x=torch.Tensor.permute(x,(0,3,1,2))
        #        b=torch.cat((MSI,x),1)
        x = self.pro(R, MSI, MSI, mu)
        x = self.pro1(R, x, MSI, mu)
        x = self.pro2(R, x, MSI, mu)
        x = self.pro3(R, x, MSI, mu)
        x = self.pro4(R, x, MSI, mu)
        x = self.pro5(R, x, MSI, mu)
        x = self.pro6(R, x, MSI, mu)
        return x


class CNN_BP_SE3(nn.Module):
    def __init__(self, mu, n_DRBs=4):
        super(CNN_BP_SE3, self).__init__()
        self.mu = mu
        num = 128
        self.pro = Spectral_Pro(3, num)
        self.pro1 = Spectral_Pro(31, num)
        self.pro2 = Spectral_Pro(31 * 2, num)
        self.pro3 = Spectral_Pro(31 * 3, num)
        self.pro4 = Spectral_Pro(31 * 4, num)
        self.pro5 = Spectral_Pro(31 * 5, num)
        self.pro6 = Spectral_Pro(31 * 6, num)
        self.pro7 = Spectral_Pro(31 * 7, 64)
        self.pro8 = Spectral_Pro(31 * 8, 64)

    def forward(self, R, R_inv, MSI):
        mu = self.mu
        #        x=torch.tensordot(MSI, R_inv, dims=([1], [1]))
        #        x=torch.Tensor.permute(x,(0,3,1,2))
        #        x1=torch.cat((MSI,x),1)
        x1 = MSI
        x = self.pro(R, x1, MSI, mu)
        x1 = x
        x = self.pro1(R, x1, MSI, mu)
        x1 = torch.cat((x1, x), 1)
        x = self.pro2(R, x1, MSI, mu)
        x1 = torch.cat((x1, x), 1)
        x = self.pro3(R, x1, MSI, mu)
        x1 = torch.cat((x1, x), 1)
        x = self.pro4(R, x1, MSI, mu)
        x1 = torch.cat((x1, x), 1)
        x = self.pro5(R, x1, MSI, mu)
        x1 = torch.cat((x1, x), 1)
        x = self.pro6(R, x1, MSI, mu)
        x1 = torch.cat((x1, x), 1)
        x = self.pro7(R, x1, MSI, mu)
        x1 = torch.cat((x1, x), 1)
        x = self.pro8(R, x1, MSI, mu)
        return x


class RTGB(nn.Module):
    def __init__(self, channel, width, height):
        super(RTGB, self).__init__()
        self.c_rtgb = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(channel, channel, (1, 1)),  # 不能padding
            nn.Sigmoid()
        )
        self.w_rtgb = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(width, width, (1, 1)),
            nn.Sigmoid()
        )
        self.h_rtgb = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(height, height, (1, 1)),
            nn.Sigmoid()
        )
        # print('实例化')

    def forward(self, x):
        # print("之前的B,C,W,H:{}".format(x.shape))

        c_1 = self.c_rtgb(x)  # 计算w*h面上的均值，是一个1*C的向量
        # print("B,C,W,H:{}".format(x.shape))

        x = x.permute(0, 2, 1, 3)  # 把宽度放到第一个维度，对C*H进行卷积
        # print("B,W,C,H:{}".format(x.shape))
        w_1 = self.w_rtgb(x)  # 计算C*H面上的均值，是一个1*W的向量
        x = x.permute(0, 3, 1, 2)  # 把H轴放到第一个维度，对W*C进行卷积
        # print("B,H,W,C:{}".format(x.shape))

        h_1 = self.h_rtgb(x)  # 计算W*C面上的均值，是一个1*H的向量
        cb, cc, cw, ch = c_1.shape
        wb, wc, ww, wh = w_1.shape
        hb, hc, hw, hh = h_1.shape  # 第一个是批量，第二个是通道数,批量都是一样的
        # print("c_1：{}".format(c_1.shape))
        # print("w_1：{}".format(w_1.shape))
        # print("h_1：{}".format(h_1.shape))
        matrix3d = torch.empty(cb, wc, hc).cuda()
        for i in range(0, cb - 1):
            matrix3d[i] = torch.outer(w_1.view(cb, -1)[i], h_1.view(cb, -1)[i])  # Kronecker product得到bachsize个W*H的矩阵
        # print("应该是带batch的三维的张量的{}".format(matrix3d.shape))
        matrix4d = torch.empty(cb, cc, wc, hc).cuda()
        for i in range(0, cb - 1):
            # print("一个c_1:{}".format(c_1.view(cb,-1)[i].shape))
            # print("一个matrix3d[i]:{}:".format(matrix3d[i].view(-1).shape))
            matrix4d[i] = torch.outer(c_1.view(cb, -1)[i], matrix3d[i].view(-1)).view(cc, wc,
                                                                                      hc)  # Kronecker product积操作，得到product得到bachsize个W个C*(W*H)的二维张量
        # print("应该是batch的四维的张量的{}".format(matrix4d.shape))
        # output = max4dx.unsqueeze(0).view(cb,cc, wc, hc)  # 将张量重新变形为C*W*H的三位张量，ouput就是秩1张量
        output = matrix4d
        return output


class DRTLM(nn.Module):
    def __init__(self, channel, width, height):
        super(DRTLM, self).__init__()
        self.rtgb1 = RTGB(channel, width, height)
        self.rtgb2 = RTGB(channel, width, height)
        self.rtgb3 = RTGB(channel, width, height)
        self.rtgb4 = RTGB(channel, width, height)
        self.conv = nn.Conv2d(channel * 5, channel, (3, 3), padding=1)  # 因为要进行Hadamard product，所示与输入时的通道一致

    def forward(self, x):
        o1 = self.rtgb1(x)  # x是C*W*H的  o1也是    o2也是
        o2 = self.rtgb2(x - o1)
        o3 = self.rtgb3(x - o1 - o2)
        o4 = self.rtgb4(x - o1 - o2 - o3)
        o5 = self.rtgb4(x - o1 - o2 - o3 - o4)
        # print(o1.shape)
        # o1+o2这种是后来加的
        o = torch.cat((o1, o1 + o2, o1 + o2 + o3, o1 + o2 + o3 + o4, o1 + o2 + o3 + o4 + o5), dim=1)
        # print("秩1拼接后的张量：{}".format(o.shape))
        output = self.conv(o)  # 学习CP分解的系数
        return output


class CNN_CP(nn.Module):
    def __init__(self, in_channel, cpin_channel, out_channel, width, height):
        super(CNN_CP, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, 64, (3, 3), padding=1)
        self.conv2 = nn.Sequential(  # 特征提取？卷积+relu   编码？
            nn.Conv2d(64, 128, (3, 3), padding=1),
            # nn.ReLU(),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
            nn.Conv2d(128, cpin_channel, (3, 3), padding=1)
        )
        self.drtlm = DRTLM(cpin_channel, width, height)  # CP分解、
        # 尝试0       好像是batchsize=16时  4.16   8.43    同时第一步的激活函数为ReLU
        #        self.conv2= nn.Sequential(
        #                nn.Conv2d(cpin_channel,128,(3,3),padding=1),
        #                nn.Conv2d(128,out_channel,(3,3),padding=1)
        #                )
        # 尝试1       batchsize=64时，结果不好
        #        self.conv2= nn.Sequential(
        #                nn.Conv2d(cpin_channel,128,(3,3),padding=1),
        #                nn.LeakyReLU(negative_slope=0.2, inplace=False),
        #                nn.Conv2d(128,out_channel,(3,3),padding=1)
        #                )
        # 尝试2  设置batchsize=64  200 EPOCH ，    5.9677   10.2196    下降很慢
        #      设置batchsize=32  200 EPOCH       4.38  8.09
        #      设置batchsize=16  100 EPOCH       4.267254811038313   7.8634744

        #        self.conv2= nn.Sequential(                                              #
        #                nn.Conv2d(cpin_channel,128,(3,3),padding=1),
        #                nn.Conv2d(128,256,(3,3),padding=1) ,
        #                nn.LeakyReLU(negative_slope=0.2, inplace=False),
        #                nn.Conv2d(256,128,(3,3),padding=1) ,
        #                nn.Conv2d(128,out_channel,(3,3),padding=1)
        #                )
        # 尝试3
        #      设置batchsize=16  200 EPOCH     4.388070108591077 7.847916
        #
        #        self.conv2= nn.Sequential(                                              #
        #                nn.Conv2d(cpin_channel,128,(3,3),padding=1),
        #                nn.LeakyReLU(negative_slope=0.2, inplace=False),
        #                nn.Conv2d(128,out_channel,(3,3),padding=1)
        #                )
        # 尝试4
        self.conv3 = nn.Sequential(  # 尝试残差
            nn.Conv2d(cpin_channel, 128, (3, 3), padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
            nn.Conv2d(128, 128, (3, 3), padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
            nn.Conv2d(128, 128, (3, 3), padding=1),
            AWCA(128),
            nn.Conv2d(128, cpin_channel, (3, 3), padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(cpin_channel, 128, (3, 3), padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
            nn.Conv2d(128, out_channel, (3, 3), padding=1),
        )

    def forward(self, x):
        '''
        try:
            print("原始的大小：{}".format(x.shape))
        except:
            print(x)
        '''
        x1 = self.conv1(x)
        x2 = self.conv2(x1)  # 特征提取
        # print("特征提取后的大小：{}".format(x1.shape))

        x3 = self.drtlm(x2)
        # print("x2:{}".format(x2.shape))        # 做CP分解
        # print("x1:{}".format(x1.shape))
        x4 = x3 * x2  # 做Hadamard product    还是cpin_channel的通道数
        # print("x3:{}".format(x3.shape))
        # +x0是后来加的
        x5 = self.conv3(x4 + x1)  # 后续进行卷积训练，重建,输出31个通道的图像       #残差时改为cpin_channel的通道数
        # 普通的
        #       return x4
        # 残差1
        x6 = self.conv4(x4 + x1 + x5)

        return x6
# 残差2
#        x5 = self.conv2(x3+s4)
#        x6 = self.conv2(x4+s5)
#        output = self.conv3(x6)
#
#
#        return output


