import os
import sys
import torch
from torch import Tensor
import argparse
import json
import soundfile as sf
from utility.data_utils_4track import DnR_OTF, DnR_eval


dataset = DnR_eval(
    path="Process/test_list.npy"
)
for batch_idx, data in enumerate(dataset):
    batch_mixture, batch_source = data
    print(batch_mixture.shape, batch_source.shape)
    # sf.write(f"test_mix_{batch_idx}.wav", batch_mixture.squeeze(0), 44100)
    for j in range(batch_source.size(0)):
        print(batch_source[j].shape)
        # sf.write(f"test_source_{batch_idx}_{j}.wav", batch_source[j].squeeze(0), 44100)
    break