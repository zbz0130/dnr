'''
Author: 李凯 lk21@mails.tsinghua.edu.cn
Date: 2023-10-18 10:24:45
LastEditors: 李凯 lk21@mails.tsinghua.edu.cn
LastEditTime: 2024-03-04 13:18:06
FilePath: /data2/MP3D-Separation/evaluated_mac_params.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
'''
###
# Author: Kai Li
# Date: 2021-06-20 01:32:22
# LastEditors: Please set LastEditors
# LastEditTime: 2022-10-04 15:21:28
###
import os
import argparse
import json
import time
import torch
import torch.nn as nn
from tdanet_1d_crossblock_lowfreqsplit import TDANetFast1DCrossBlockLowfreqsplit
from BSRNN_single_split_v6 import Separator
from ptflops import get_model_complexity_info
from rich import print

def check_parameters(net):
    """
        Returns module parameters. Mb
    """
    parameters = sum(param.numel() for param in net.parameters())
    return parameters / 10 ** 6


parser = argparse.ArgumentParser()
parser.add_argument(
    "--exp_dir", default="exp/tmp", help="Full path to save best validation model"
)

audiomodel = Separator(feature_dim=128, num_repeat=12, num_output=3)
# audiomodel = TDANetFast1DCrossBlockLowfreqsplit()

with torch.cuda.device(8):
    a = torch.randn(1, 1, 44100).cuda()
    total_macs = 0
    total_params = 0
    # DPRNN
    model = audiomodel.cuda()
    with torch.no_grad():
        macs, params = get_model_complexity_info(
            model, (16000,), as_strings=False, print_per_layer_stat=True, verbose=False
        )
    print(model(a).shape)
    # model = audiomodel.cuda()
    # macs, params = get_model_complexity_info(
    #     model, (1,16000), as_strings=False, print_per_layer_stat=True, verbose=False
    # )
    total_macs += macs
    total_params += params
    # model = nn.Conv1d(1, 512, 64, 16).cuda()
    # macs, params = get_model_complexity_info(model, (1, 32000), as_strings=False,
    #                                                 print_per_layer_stat=True, verbose=False)
    # total_macs += macs
    # total_params += params

    # model = nn.ConvTranspose1d(512, 1, 64, 16).cuda()
    # macs, params = get_model_complexity_info(model, (512, 2000), as_strings=False,
    #                                                 print_per_layer_stat=True, verbose=False)
    # total_macs += macs*2
    # total_params += params*2
    # print(model(a, v).shape)
    print("MACs: ", total_macs / 10.0 ** 9)
    print("Params: ", total_params / 10.0 ** 6)
    # for i in range(1000):
    #     model(a)
