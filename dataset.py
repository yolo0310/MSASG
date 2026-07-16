import glob
import os

import hdf5storage as h5
import torch
import torch.utils.data as data
import numpy as np
import random


def create_F2():
    return np.array([
        [0.02353544, 0.02918394, 0.03389103, 0.04048095, 0.0433052, 0.04707087,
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
         0.0593093]
    ], dtype=np.float32)


class MYDataset(data.Dataset):
    def __init__(self, data_path, patch_size=64, is_train=True):
        data_names = glob.glob(os.path.join(data_path, '*.mat'))
        self.keys = data_names
        self.patch_size = patch_size
        self.is_train = is_train
        self.R = create_F2()  # 3 x 31

    def __len__(self):
        return len(self.keys)

    def _to_chw(self, arr):
        # arr can be HxWxC or CxHxW; return CxHxW
        if arr.ndim == 3 and arr.shape[-1] < arr.shape[0]:
            return arr.transpose(2, 0, 1)
        return arr

    def _minmax_per_band(self, x):
        # x: CxHxW, robust min-max with percentile clipping
        c, h, w = x.shape
        x_ = x.reshape(c, -1)
        lo = np.percentile(x_, 0.5, axis=1, keepdims=True)
        hi = np.percentile(x_, 99.5, axis=1, keepdims=True)
        scale = (hi - lo)
        scale[scale < 1e-6] = 1.0
        x_ = (x_ - lo) / scale
        x_ = np.clip(x_, 0.0, 1.0)
        return x_.reshape(c, h, w)

    def _random_crop(self, msi, hsi):
        # msi: 3xHxW, hsi: 31xHxW
        ph = self.patch_size
        H, W = msi.shape[1], msi.shape[2]
        if H == ph and W == ph:
            return msi, hsi
        if H < ph or W < ph:
            # pad reflect
            pad_h = max(0, ph - H)
            pad_w = max(0, ph - W)
            msi = np.pad(msi, ((0, 0), (0, pad_h), (0, pad_w)), mode='reflect')
            hsi = np.pad(hsi, ((0, 0), (0, pad_h), (0, pad_w)), mode='reflect')
            H, W = msi.shape[1], msi.shape[2]
        top = 0
        left = 0
        if self.is_train:
            top = random.randint(0, H - ph)
            left = random.randint(0, W - ph)
        else:
            top = (H - ph) // 2
            left = (W - ph) // 2
        return msi[:, top:top + ph, left:left + ph], hsi[:, top:top + ph, left:left + ph]

    def _augment(self, msi, hsi):
        # shared flips/rotations to keep alignment
        if random.random() < 0.5:
            msi = np.flip(msi, axis=2)
            hsi = np.flip(hsi, axis=2)
        if random.random() < 0.5:
            msi = np.flip(msi, axis=1)
            hsi = np.flip(hsi, axis=1)
        k = random.randint(0, 3)
        if k:
            msi = np.rot90(msi, k, axes=(1, 2))
            hsi = np.rot90(hsi, k, axes=(1, 2))
        # mild brightness/gamma jitter applied consistently to both
        if random.random() < 0.3:
            gamma = random.uniform(0.9, 1.1)
            msi = np.clip(msi ** gamma, 0.0, 1.0)
            hsi = np.clip(hsi ** gamma, 0.0, 1.0)
        # slight Gaussian noise on MSI only
        if random.random() < 0.25:
            noise_std = random.uniform(0.0, 0.01)
            msi = np.clip(msi + np.random.normal(0.0, noise_std, size=msi.shape).astype(np.float32), 0.0, 1.0)
        return msi, hsi

    def __getitem__(self, index):
        mat = h5.loadmat(self.keys[index])
        # read HSI with robust key fallback or auto-detection
        hsi_keys = ['HSI', 'hsi', 'HS', 'hyper', 'Hyper', 'GT', 'gt', 'HR', 'hr']
        hyper = None
        for k in hsi_keys:
            if k in mat:
                hyper = np.array(mat[k], dtype=np.float32)
                break
        if hyper is None:
            # auto-detect: pick first ndarray with a 31-length spectral dim
            for v in mat.values():
                if isinstance(v, np.ndarray) and v.ndim >= 3:
                    if 31 in (v.shape[0], v.shape[-1]):
                        hyper = np.array(v, dtype=np.float32)
                        break
        if hyper is None:
            raise KeyError('No HSI-like key found. Tried keys: {} and auto-detection failed.'.format(hsi_keys))

        # derive MSI if RGB/MSI not present
        if 'RGB' in mat:
            rgb = np.array(mat['RGB'], dtype=np.float32)
        elif 'MSI' in mat:
            rgb = np.array(mat['MSI'], dtype=np.float32)
        else:
            hsi_chw = self._to_chw(hyper)
            msi = np.tensordot(self.R, hsi_chw, axes=([1], [0]))  # 3xHxW
            rgb = msi.transpose(1, 2, 0)  # HxWx3

        # to CxHxW and normalize per band to [0,1]
        hsi = self._to_chw(hyper)
        msi = self._to_chw(rgb)
        hsi = self._minmax_per_band(hsi)
        msi = self._minmax_per_band(msi)

        # random crop to patch, then augment
        msi, hsi = self._random_crop(msi, hsi)
        if self.is_train:
            msi, hsi = self._augment(msi, hsi)

        # ensure contiguous and convert to tensors
        msi = np.ascontiguousarray(msi)
        hsi = np.ascontiguousarray(hsi)
        msi_t = torch.from_numpy(msi.astype(np.float32))
        hsi_t = torch.from_numpy(hsi.astype(np.float32))
        return msi_t, hsi_t

