# from ctypes.wintypes import tagRECT
import torch
from torch.utils.data import Dataset
import h5py
import random
import itertools
import json
import os
import numpy as np
from tqdm import tqdm
import soundfile as sf
    
from torchaudio.transforms import Resample
from torchaudio.functional import highpass_biquad
# from scipy import signal

class DnR_OTF(Dataset):
    def __init__(self, path, num_iter_per_epoch=10000, sr=44100, session_length=3):
        super(DnR_OTF, self).__init__()

        self.track = ['music', 'sfx', 'speech']

        self.data_path = np.load(path)
        self.sr = sr
        self.session_length = session_length
        self.num_iter_per_epoch = num_iter_per_epoch

        self.dataset = []
        for i in range(len(self.data_path)):
            self.dataset.append(h5py.File(self.data_path[i], 'r'))
    
    def __getitem__(self, index):
        
        song_idx = torch.randint(len(self.data_path), (len(self.track),))
        tracks = [self.dataset[song_idx[i]] for i in range(len(self.track))]
        
        mixture, source = self.sampling(tracks, self.sr, self.session_length)

        return mixture.unsqueeze(0).float(), source.unsqueeze(1).float()
    
    def __len__(self):
        return self.num_iter_per_epoch

    def sampling(self, tracks, sr=44100, session_length=3):

        track_segment_idx = [torch.randint(tracks[i][self.track[i]+'_VAD'].shape[0], (1,))[0] for i in range(len(self.track))]
        track_tensor = [torch.from_numpy(tracks[i][self.track[i]+'_VAD'][track_segment_idx[i]]).float() for i in range(len(self.track))]  # C, T

        # energy rescaling
        rescale_snr = []
        for _ in range(len(self.track)):
            rescale_snr.append(random.uniform(-10, 10))
        track_tensor = [track_tensor[i] * np.power(10, rescale_snr[i]/20.) for i in range(len(self.track))]

        # randomly drop tracks
        presence_prob = []
        for _ in range(len(self.track)):
            presence_prob.append(float(random.uniform(0, 1) > 0.1))
        track_tensor = [track_tensor[i] * presence_prob[i] for i in range(len(self.track))]

        track_session_idx = [torch.randint(track_tensor[i].shape[-1]-sr*session_length, (1,))[0] for i in range(len(self.track))]
        track_tensor = [track_tensor[i][track_session_idx[i]:track_session_idx[i]+sr*session_length] for i in range(len(self.track))]
        
        source = torch.stack(track_tensor, 0)
        mixture = source.sum(0)

        max_scale = np.max([mixture.abs().max().data.item(), source.abs().max().data.item()])

        if max_scale > 0:
            mixture = mixture / max_scale
            source = source / max_scale

        return mixture, source


class DnR_eval(Dataset):
    def __init__(self, path):
        super(DnR_eval, self).__init__()

        self.track = ['music', 'sfx', 'speech']

        self.data_path = np.load(path)
        self.dataset = []
        for i in range(len(self.data_path)):
            self.dataset.append(h5py.File(self.data_path[i], 'r'))
    
    def __getitem__(self, index):
        
        dataset = self.dataset[index]

        source = [dataset[self.track[i]] for i in range(3)]

        source_tensor = [torch.from_numpy(source[i][:]).float() for i in range(3)] # 2, T
        source_tensor = torch.stack(source_tensor, 0)
        mixture_tensor = source_tensor.sum(0)

        return mixture_tensor.unsqueeze(0).float(), source_tensor.unsqueeze(1).float()
    
    def __len__(self):
        return len(self.data_path)