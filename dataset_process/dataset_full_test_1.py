# dataloader file for metamaterial application

from __future__ import print_function, division
import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset, DataLoader

class EMDataset(Dataset):
    """dataset loader"""

    def __init__(self, dir, data_input, model, transform=None, dataset=None,
                 with_img=False, img_var=None):
        """
        Args:
            dir (string): Path to the .mat file that contains the data.
            data_input (string): variable name of the data.
            transform (callable, optional): Optional transform to be applied
                on a sample.
            with_img (bool): if True, __getitem__ returns (waveform, geometry_img)
                instead of just the waveform. Freeform only.
            img_var (str, optional): geometry variable name, defaults to
                'img_' + data_input (i.e. img_train / img_test).
        """
        self.with_img = bool(with_img)
        wanted = [data_input]
        if self.with_img:
            img_var = img_var or f"img_{data_input}"
            wanted.append(img_var)
        self.x = loadmat(dir, variable_names=wanted)
        if model == 'train':
            if dataset == 'New_Dielectric':
                self.input_data = self.x.get(data_input) * 1000
                self.input_data = self.input_data.reshape(12000,1,-1)
            elif dataset == 'Dielectric':
                self.input_data = self.x.get(data_input) * 1000
                self.input_data = self.input_data.reshape(4000, 1, -1)
            elif dataset == 'Freeform':
                self.input_data = self.x.get(data_input) * 10
                self.input_data = self.input_data.reshape(50000, 3, -1)
        else:
            if dataset == 'New_Dielectric':
                self.input_data = self.x.get(data_input) * 1000
                self.input_data = self.input_data.reshape(2999, 1, -1)
            elif dataset == 'Dielectric':
                self.input_data = self.x.get(data_input) * 1000
                self.input_data = self.input_data.reshape(1000, 1, -1)
            elif dataset == 'Freeform':
                self.input_data = self.x.get(data_input) * 10
                self.input_data = self.input_data.reshape(10000, 3, -1)

        self.input_data = np.ascontiguousarray(self.input_data.astype(np.float32))
        self.input_data = torch.from_numpy(self.input_data)

        self.img_data = None
        if self.with_img:
            if dataset != 'Freeform':
                raise ValueError("with_img is only supported for the Freeform dataset")
            img = self.x.get(img_var)
            if img is None:
                raise KeyError(f"geometry variable '{img_var}' not found in {dir}")
            img = np.ascontiguousarray(np.asarray(img).astype(np.float32))
            if img.shape[0] != self.input_data.shape[0]:
                raise ValueError(f"img '{img_var}' has {img.shape[0]} samples but "
                                 f"'{data_input}' has {self.input_data.shape[0]}")
            self.img_data = torch.from_numpy(img)  # [N, 64, 64]

    def __len__(self):
        return self.input_data.shape[0]

    def __getitem__(self, index):
        if self.with_img:
            return self.input_data[index], self.img_data[index]
        return self.input_data[index]

