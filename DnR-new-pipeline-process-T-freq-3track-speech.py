# %%
from __future__ import print_function
import argparse

import torch
from torch.utils.data import DataLoader
import torch.optim as optim
from accelerate import Accelerator
import torch.fft
from tqdm import tqdm
from torch import autograd
from datetime import timedelta
import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import time
from datetime import datetime

from tdanet_1d_crossblock_lowfreqsplit import TDANetFast1DCrossBlockLowfreqsplit as Separator
import utility.data_utils_4track as data_utils
from utility.sdr import SNR_sony

from accelerate import DistributedDataParallelKwargs
ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

from torch.utils.tensorboard import SummaryWriter


# %%
# prepare exp folder
base_dir = "/home/likai/ssd3/dnr-separation/Exps"
exp_name = 'tdanet1d_crossblock_lowfreqsplit-DnR-img85'

exp_path = os.path.join(base_dir, "EXP", exp_name)

os.makedirs(exp_path, exist_ok=True)

current_time = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
writer = SummaryWriter(log_dir=os.path.join(exp_path, current_time))

# global params

parser = argparse.ArgumentParser(description=exp_name)
parser.add_argument('--batch-size', type=int, default=1,
                    help='input batch size for training')
parser.add_argument('--epochs', type=int, default=500,
                    help='number of epochs to train')
parser.add_argument('--cuda', action='store_true', default=True,
                    help='enables CUDA training')
parser.add_argument('--lr', type=float, default=1e-3,
                    help='learning rate')
parser.add_argument('--seed', type=int, default=20211121,
                    help='random seed')
parser.add_argument('--sr', type=int, default=44100,
                    help='sample rate')
parser.add_argument('--train-length', type=int, default=3,
                    help='session length in seconds')
parser.add_argument('--session-length', type=int, default=3,
                    help='session length in seconds')
parser.add_argument('--target-length', type=int, default=1,
                    help='target length in seconds')
parser.add_argument('--num-iter-per-epoch', type=int, default=10000,
                    help='number of iterations in an epoch')
parser.add_argument('--save', type=str,  default=os.path.join(exp_path, current_time, 'model'),
                    help='path to save the best model')

args, _ = parser.parse_known_args()
args.cuda = args.cuda and torch.cuda.is_available()

num_gpu = torch.cuda.device_count()

if args.cuda:
    torch.cuda.manual_seed(args.seed)
    kwargs = {'num_workers': num_gpu*4, 'pin_memory': True}
else:
    kwargs = {}

training_data_list = '/home/likai/ssd3/dnr-separation/Process/Processed_MUSIC_ALL_DATA.npy'
validation_data_list = '/home/likai/ssd3/dnr-separation/Process/val_list.npy'

def freq_MAE(estimation, target, win=2048, stride=512):
    est_spec = torch.stft(estimation.view(-1, estimation.shape[-1]), n_fft=win, hop_length=stride, 
                          window=torch.hann_window(win).to(estimation.device).float(),
                          return_complex=True)
    est_target = torch.stft(target.view(-1, target.shape[-1]), n_fft=win, hop_length=stride, 
                            window=torch.hann_window(win).to(estimation.device).float(),
                            return_complex=True)
    return (est_spec.real - est_target.real).abs().mean() + (est_spec.imag - est_target.imag).abs().mean()

def train(epoch, model, optimizer):
    start_time = time.time()
    model.train()
    train_loss = 0.
    
    for batch_idx, data in enumerate(train_loader):
        batch_mixture, batch_source = data
        
        optimizer.zero_grad()
        output = model(batch_mixture)
        # print(output.shape, batch_source.shape)
        batch_source = batch_source.squeeze(2)
        freq_L1 = freq_MAE(output, batch_source)
        wave_L1 = (output - batch_source).abs().mean()
        loss_all = freq_L1 + wave_L1
        # freq_L1, mag_L1 = freq_MAE(output, batch_source)
        # loss_all = freq_L1 + mag_L1

        accelerator.backward(loss_all)
        accelerator.clip_grad_norm_(model.parameters(), 5.)
        train_loss += freq_L1.data.item()
        optimizer.step()

        if accelerator.is_main_process:

            writer.add_scalar('Loss/freq_L1', freq_L1.data.item(), (epoch-1)*args.dataset_len+batch_idx+1)
            writer.add_scalar('Loss/wave_L1', wave_L1.data.item(), (epoch-1)*args.dataset_len+batch_idx+1)
            # writer.add_scalar('Loss/mag_L1', mag_L1.data.item(), (epoch-1)*args.dataset_len+batch_idx+1)
            #print(reg_loss.data.item())

            if (batch_idx+1) % args.log_step == 0:
                elapsed = time.time() - start_time
                print('| epoch {:3d} | {:5d}/{:5d} batches | ms/batch {:5.2f} | freq L1 {:5.4f} |'.format(
                    epoch, batch_idx+1, len(train_loader),
                    elapsed * 1000 / (batch_idx+1), train_loss / (batch_idx+1)))
    
    train_loss /= (batch_idx+1)
    if accelerator.is_main_process:
        print('-' * 99)
        print('    | end of training epoch {:3d} | time: {:5.2f}s | freq L1 {:5.4f} |'.format(
                epoch, (time.time() - start_time), train_loss))
    
    return train_loss
        
def test(epoch, model, val_dataset_len):
    start_time = time.time()
    model.eval()
    source_type = ['music', 'sfx', 'speech']
    music_loss = []
    sfx_loss = []
    speech_loss = []
    
    for batch_idx, data in tqdm(enumerate(validation_loader)):
        batch_mixture, batch_source = data
        batch_source = batch_source.squeeze(2)
        batch_size = batch_mixture.shape[0]
        
        with torch.no_grad():
            est_source = model(batch_mixture).to(batch_source.device)

        for i in range(3):
            loss = - SNR_sony(est_source[:,i], batch_source[:,i]).mean()
            # print('Source {}, Song {}, SNR {:5.4f}'.format(source_type[i], batch_idx+1, -loss.data.item()))
            if i == 0:
                music_loss.append(accelerator.gather(loss).repeat(batch_size))
            elif i == 1:
                sfx_loss.append(accelerator.gather(loss).repeat(batch_size))
            elif i == 2:
                speech_loss.append(accelerator.gather(loss).repeat(batch_size))
            
    music_loss = torch.cat(music_loss)[:val_dataset_len].mean().data.item()
    sfx_loss = torch.cat(sfx_loss)[:val_dataset_len].mean().data.item()
    speech_loss = torch.cat(speech_loss)[:val_dataset_len].mean().data.item()
    val_loss = (music_loss + sfx_loss + speech_loss) / 3.

    if accelerator.is_main_process:
        print('    | end of validation epoch {:3d} | time: {:5.2f}s | Average SNR {:5.4f} |'.format(
                epoch, (time.time() - start_time), -val_loss))
        print('Music SNR {:5.4f}, Sfx SNR {:5.4f}, Speech SNR {:5.4f}'.format(-music_loss, -sfx_loss, -speech_loss))
        print('-' * 99)
        writer.add_scalar('Loss/music_SNR', -music_loss, epoch)
        writer.add_scalar('Loss/sfx_SNR', -sfx_loss, epoch)
        writer.add_scalar('Loss/speech_SNR', -speech_loss, epoch)
        writer.add_scalar('Loss/avg_SNR', -val_loss, epoch)
    
    return music_loss, sfx_loss, speech_loss, val_loss

# %%
# main
if __name__ == "__main__":
    torch.distributed.init_process_group(backend="nccl", timeout=timedelta(7200))
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    # accelerator = Accelerator()

    train_loader = DataLoader(data_utils.DnR_OTF(training_data_list, args.num_iter_per_epoch*args.batch_size*num_gpu, 
                                                   args.sr, args.train_length), 
                              batch_size=args.batch_size, 
                              **kwargs)

    validation_loader = DataLoader(data_utils.DnR_OTF(validation_data_list), 
                                   batch_size=1, 
                                   shuffle=False, 
                                   **kwargs)

    args.dataset_len = len(train_loader) // num_gpu
    args.log_step = args.dataset_len // 100
    args.val_len = len(validation_loader)

    # model = Separator(feature_dim=64, num_repeat=8)
    model = Separator(num_sources=3)
    # model = Separator(num_repeat=12, num_output=3)
    # model = Separator(target_type=args.target)
    starting_epoch = 1
    # current_lr = args.lr * (0.98 ** 63)
    current_lr = args.lr
    
    # load checkpoint
    # if os.path.exists("/apdcephfs/private_jusperli/music_separation_v2/DnR/EXP/DnR-L1-BSRNN-small-luo-speech-train-eval-3track-cleandatas-resume-1/2023-04-02-11-02-32/model_avg.pt"):
    #     checkpoint = torch.load("/apdcephfs/private_jusperli/music_separation_v2/DnR/EXP/DnR-L1-BSRNN-small-luo-speech-train-eval-3track-cleandatas-resume-1/2023-04-02-11-02-32/model_avg.pt")
    #     starting_epoch = 122
    #     model.load_state_dict(checkpoint)
    
    optimizer = optim.AdamW(model.parameters(), lr=current_lr)

    model, optimizer, train_loader, validation_loader = accelerator.prepare(model, optimizer, train_loader, validation_loader)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)

    if accelerator.is_main_process:
        writer = SummaryWriter(log_dir=os.path.join(exp_path, current_time))

        s = 0
        for param in model.parameters():
            s += np.product(param.size())
        print('# of parameters: '+str(s/1e6)+" M")

    training_loss = []
    music_loss = []
    sfx_loss = []
    speech_loss = []
    val_loss = []
    decay_cnt = 0
    # test(0, model, args.val_len)
    for epoch in range(starting_epoch, args.epochs + 1):
        training_loss.append(train(epoch, model, optimizer))
        this_music_loss, this_sfx_loss, this_speech_loss, this_val_loss = test(epoch, model, args.val_len)
        music_loss.append(this_music_loss)
        sfx_loss.append(this_sfx_loss)
        speech_loss.append(this_speech_loss)
        val_loss.append(this_val_loss)
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            if training_loss[-1] == np.min(training_loss):
                print('      Best training model found.')
                print('-' * 99)
            if music_loss[-1] == np.min(music_loss):
                # save current best model
                accelerator.save(accelerator.unwrap_model(model).state_dict(), args.save + '_music.pt')
                print('      Best music model found and saved.')
                print('-' * 99)
            if sfx_loss[-1] == np.min(sfx_loss):
                # save current best model
                accelerator.save(accelerator.unwrap_model(model).state_dict(), args.save + '_effect.pt')
                print('      Best effect model found and saved.')
                print('-' * 99)
            if speech_loss[-1] == np.min(speech_loss):
                # save current best model
                accelerator.save(accelerator.unwrap_model(model).state_dict(), args.save + '_dialog.pt')
                print('      Best dialog model found and saved.')
                print('-' * 99)
            if val_loss[-1] == np.min(val_loss):
                # save current best model
                accelerator.save(accelerator.unwrap_model(model).state_dict(), args.save + '_avg.pt')
                print('      Best avg model found and saved.')
                print('-' * 99)
            decay_cnt += 1
        # lr decay
        scheduler.step(-this_val_loss)
        if np.min(music_loss) not in music_loss[-10:] and np.min(sfx_loss) not in sfx_loss[-10:] and np.min(speech_loss) not in speech_loss[-10:] and np.min(val_loss) not in val_loss[-10:]:
            break