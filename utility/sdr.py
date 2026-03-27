import numpy as np
from itertools import permutations
import torch

# Pytorch implementation with batch processing
def calc_sdr_torch(estimation, origin, mask=None):
    """
    batch-wise SDR caculation for one audio file on pytorch Variables.
    estimation: (batch, nsample)
    origin: (batch, nsample)
    mask: an optional mask for sequence masking. This is for cases where zero-padding was applied at the end and should not be consider for SDR calculation.
    """
    
    if mask is not None:
        origin = origin * mask
        estimation = estimation * mask
        
    def calculate(estimation, origin):
        origin_power = torch.pow(origin, 2).sum(1, keepdim=True) + 1e-8  # (batch, 1)
        scale = torch.sum(origin*estimation, 1, keepdim=True) / origin_power  # (batch, 1)

        est_true = scale * origin  # (batch, nsample)
        est_res = estimation - est_true  # (batch, nsample)

        true_power = torch.pow(est_true, 2).sum(1) + 1e-8
        res_power = torch.pow(est_res, 2).sum(1) + 1e-8

        return 10*torch.log10(true_power) - 10*torch.log10(res_power)  # (batch, )
        
    best_sdr = calculate(estimation, origin)
    
    return best_sdr

def calc_snr_torch(estimation, origin, power_norm=False, dynamic=True):
    """
    batch-wise SNR caculation for one audio file on pytorch Variables.
    estimation: (batch, T)
    origin: (batch, T)
    """
    
    eps = torch.finfo(torch.float32).eps

    batch_est, T = estimation.shape
    batch_ori = origin.shape[0]

    origin_power = torch.pow(origin, 2).view(batch_est, -1).sum(1)
    is_silent = 1 - (origin_power > eps).type(origin_power.type())

    if dynamic:
        scale = is_silent
    else:
        scale = 0
        
    if power_norm:
        estimation_power = estimation.pow(2).view(batch_ori, -1).sum(1) + eps
        estimation_power = estimation_power.view(-1, 1)

        # ignore silent targets
        estimation = is_silent.view(-1, 1) * estimation + (1 - is_silent.view(-1, 1)) * estimation / estimation_power.sqrt() * (origin_power.view(-1, 1) + eps).sqrt()

    noise_power = (estimation - origin).pow(2).view(batch_ori, -1).sum(1)
        
    return 10*torch.log10(origin_power + eps + scale) - 10*torch.log10(noise_power + eps + scale)  # (batch, )

def calc_freq_snr_torch(estimation, origin, dynamic=True):
    """
    batch-wise SNR caculation for one audio file on pytorch Variables.
    estimation: (batch, F, T)
    origin: (batch, F, T)
    """
    
    eps = torch.finfo(torch.float32).eps

    batch_est, F, T = estimation.shape
    batch_ori = origin.shape[0]

    origin_power_real = origin.real.pow(2).mean(1).mean(1)  # B
    origin_power_imag = origin.imag.pow(2).mean(1).mean(1)  # B

    is_silent = 1 - (origin_power_real + origin_power_imag > eps).type(origin_power_real.type())

    if dynamic:
        scale = is_silent
    else:
        scale = 0

    noise = estimation - origin
    noise_power_real = noise.real.pow(2).mean(1).mean(1)  # B
    noise_power_imag = noise.imag.pow(2).mean(1).mean(1)  # B
        
    return 10*torch.log10(origin_power_real + origin_power_imag + eps + scale) - 10*torch.log10(noise_power_real + noise_power_imag + eps + scale)  # (batch, )

def batch_SDR_torch(estimation, origin, mask=None, zero_mean=False, return_perm=False):
    """
    batch-wise SDR caculation for multiple audio files.
    estimation: (batch, nsource, nsample)
    origin: (batch, nsource, nsample)
    mask: optional, (batch, nsample), binary
    return_perm: bool, whether to return the permutation index. Default is false.
    """
    
    batch_size_est, nsource_est, nsample_est = estimation.size()
    batch_size_ori, nsource_ori, nsample_ori = origin.size()
    
    assert batch_size_est == batch_size_ori, "Estimation and original sources should have same shape."
    assert nsource_est == nsource_ori, "Estimation and original sources should have same shape."
    assert nsample_est == nsample_ori, "Estimation and original sources should have same shape."
    
    assert nsource_est < nsample_est, "Axis 1 should be the number of sources, and axis 2 should be the signal."
    
    batch_size = batch_size_est
    nsource = nsource_est

    if zero_mean:
        estimation = estimation - estimation.mean(2).unsqueeze(2)
        origin = origin - origin.mean(2).unsqueeze(2)
    
    # SDR for each permutation
    SDR = torch.zeros((batch_size, nsource, nsource)).type(estimation.type())
    for i in range(nsource):
        for j in range(nsource):
            SDR[:,i,j] = calc_sdr_torch(estimation[:,i], origin[:,j], mask)
    
    # choose the best permutation
    SDR_max = []
    SDR_perm = []
    perm = sorted(list(set(permutations(np.arange(nsource)))))
    for permute in perm:
        sdr = []
        for idx in range(len(permute)):
            sdr.append(SDR[:,idx,permute[idx]].view(batch_size,-1))
        sdr = torch.sum(torch.cat(sdr, 1), 1)
        SDR_perm.append(sdr.view(batch_size, 1))
    SDR_perm = torch.cat(SDR_perm, 1)
    SDR_max, SDR_idx = torch.max(SDR_perm, dim=1)
    
    if not return_perm:
        return SDR_max / nsource
    else:
        return SDR_max / nsource, SDR_idx

def batch_SNR_torch(estimation, origin, zero_mean=False, power_norm=False, dynamic=True, return_perm=False):
    """
    batch-wise SNR caculation for multiple audio files.
    estimation: (batch, nsource, T)
    origin: (batch, nsource, T)
    return_perm: bool, whether to return the permutation index. Default is false.
    """
    
    batch_size_est, nsource_est, T = estimation.size()
    batch_size_ori, nsource_ori, _ = origin.size()
    
    assert nsource_est == nsource_ori, "Estimation and original sources should have same shape."
    
    batch_size = batch_size_est
    nsource = nsource_est

    if zero_mean:
        estimation = estimation - estimation.mean(2).unsqueeze(2)
        origin = origin - origin.mean(2).unsqueeze(2)
    
    # SDR for each permutation
    SNR = torch.zeros((batch_size, nsource, nsource)).to(estimation.device)
    for i in range(nsource):
        for j in range(nsource):
            SNR[:,i,j] = calc_snr_torch(estimation[:,i], origin[:,j], power_norm, dynamic)
    
    # choose the best permutation
    SNR_max = []
    SNR_perm = []
    perm = sorted(list(set(permutations(np.arange(nsource)))))
    for permute in perm:
        snr = []
        for idx in range(len(permute)):
            snr.append(SNR[:,idx,permute[idx]].view(batch_size,-1))
        snr = torch.sum(torch.cat(snr, 1), 1)
        SNR_perm.append(snr.view(batch_size, 1))
    SNR_perm = torch.cat(SNR_perm, 1)
    SNR_max, SNR_idx = torch.max(SNR_perm, dim=1)
    
    if not return_perm:
        return SNR_max / nsource
    else:
        return SNR_max / nsource, SNR_idx

def batch_freq_SNR_torch(estimation, origin, return_perm=False):
    """
    batch-wise MSE caculation for multiple audio files.
    estimation: (batch, nsource, F, T)
    origin: (batch, nsource, F, T)
    return_perm: bool, whether to return the permutation index. Default is false.
    """
    
    batch_size_est, nsource_est, F, T = estimation.size()
    batch_size_ori, nsource_ori, _, _ = origin.size()
    
    assert nsource_est == nsource_ori, "Estimation and original sources should have same shape."
    
    batch_size = batch_size_est
    nsource = nsource_est
    
    # SNR for each permutation
    SNR = torch.zeros((batch_size, nsource, nsource)).to(estimation.device)
    for i in range(nsource):
        for j in range(nsource):
            SNR[:,i,j] = calc_freq_snr_torch(estimation[:,i], origin[:,j])

    # choose the best permutation
    loss_min = []
    loss_perm = []
    perm = sorted(list(set(permutations(np.arange(nsource)))))
    for permute in perm:
        this_loss = []
        for idx in range(len(permute)):
            this_loss.append(SNR[:,idx,permute[idx]].view(batch_size,-1))
        this_loss = torch.sum(torch.cat(this_loss, 1), 1)
        loss_perm.append(this_loss.view(batch_size, 1))
    loss_perm = torch.cat(loss_perm, 1)
    loss_min, loss_idx = torch.max(loss_perm, dim=1)
    
    if not return_perm:
        return loss_min / nsource
    else:
        return loss_min / nsource, loss_idx

def SNR_sony(estimation, origin):
    """
    batch-wise SNR for dual-channel music pieces.
    estimation: (batch, 2, T)
    origin: (batch, 2, T)
    """

    eps = torch.finfo(torch.float32).eps

    origin_power = origin.pow(2).sum(-1).sum(-1) # B

    scale = 1 - (origin_power > eps).type(origin_power.type())

    residual_power = (origin - estimation).pow(2).sum(-1).sum(-1)  # B

    return 10 * (torch.log10(origin_power + scale + eps) - torch.log10(residual_power + scale + eps))