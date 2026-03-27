import torch
import numpy as np
from tqdm import tqdm
# from .BSRNN_single import Separator
# from .BSRNN_single_small_music_luo import Separator
# from .BSRNN_single_small_sfx_luo import Separator
# from tdanet_2d_crossblock_lowfreqsplit import TDANetFast2DCrossBlockLowfreqsplit as Separator
# from BSRNN_single_split_v6 import Separator
# from .BSRNN_single_MR import Separator
# from torchaudio.transforms import Resample
from tdanet_1d_crossblock_lowfreqsplit import TDANetFast1DCrossBlockLowfreqsplit as Separator

class IdentitySeparationModel:
    """
    Doesn't do any separation just passes the input back as output
    """
    def __init__(self):
        """
        Initialize your model here
        """
        # self.model_dict_speech_pro = Separator_speech().cuda()
        # # load model
        # state_dict = torch.load('my_submission/checkpoint/checkpoint-250000.pt')
        # model_dict = {}
        # for k, v in state_dict['denoise'].items():
        #     if k.startswith('module.'):
        #         model_dict[k[7:]] = v
        #     else:
        #         model_dict[k] = v
        # self.model_dict_speech_pro.load_state_dict(model_dict)
        # # self.model_dict_speech_pro.cuda()
        # # self.model_dict_speech.load_state_dict(torch.load(f''))
        # self.model_dict_speech_pro.eval()
        self.music_pretrain = Separator().cuda()
        # self.music_pretrain.load_state_dict(torch.load(f'/home/likai/ssd3/dnr-separation/Exps/EXP/bsrnn/model_avg.pt'))
        self.music_pretrain.load_state_dict(torch.load(f'Exps/EXP/tdanet1d_crossblock_lowfreqsplit-DnR-img85/2024-08-13-22-31-06/model_avg.pt'))
        # self.music_pretrain.load_state_dict(torch.load(f'/home/likai/ssd3/dnr-separation/Exps/EXP/tdanet1d_crossblock_lowfreqsplit-DnR-img85/2024-08-13-22-31-06/model_avg.pt'))
        self.music_pretrain.eval()
        
        # self.model_dict_speech = Separator().cuda()
        # self.model_dict_speech.load_state_dict(torch.load(f'/home/likai/ssd3/dnr-separation/Exps/EXP/tdanet1d_crossblock_lowfreqsplit-DnR-img85/2024-08-13-22-31-06/model_dialog.pt'))
        # self.model_dict_speech.eval()
        
        # self.model_dict_effect = Separator().cuda()
        # self.model_dict_effect.load_state_dict(torch.load(f'/home/likai/ssd3/dnr-separation/Exps/EXP/tdanet1d_crossblock_lowfreqsplit-DnR-img85/2024-08-13-22-31-06/model_effect.pt'))
        # self.model_dict_effect.eval()
        
        # self.model_dict_music = Separator().cuda()
        # self.model_dict_music.load_state_dict(torch.load(f'/home/likai/ssd3/dnr-separation/Exps/EXP/tdanet1d_crossblock_lowfreqsplit-DnR-img85/2024-08-13-22-31-06/model_music.pt'))
        # self.model_dict_music.eval()
        
        self.sr = 44100
        self.my_instruments = ['music', 'effect', 'dialog']
        self.n_tracks = len(self.instruments)
        
        
    @property
    def instruments(self):
        """ DO NOT CHANGE """
        return ['dialog', 'effect', 'music']

    def raise_aicrowd_error(self, msg):
        """ Will be used by the evaluator to provide logs, DO NOT CHANGE """
        raise NameError(msg)
    
    def wav_chunk_inference(self, model, mixture_tensor, target_length=12.0, hop_length=4.0, batch_size=1, n_tracks=3):
        """
        Input:
            mixture_tensor: Tensor, [nch, input_length]
            
        Output:
            all_target_tensor: Tensor, [nch, n_track, input_length]    
        """

        batch_mixture = mixture_tensor.float().cuda() # [1, nch, T]
        # print(batch_mixture.shape, [:,:int(self.sr*24)])

        # split data into segments
        batch_length = batch_mixture.shape[-1]

        session = int(self.sr * target_length)
        target = int(self.sr * target_length)
        ignore = (session - target) // 2
        hop = int(self.sr * hop_length)
        tr_ratio = target_length / hop_length
        if ignore > 0:
            zero_pad = torch.zeros(batch_mixture.shape[0], batch_mixture.shape[1], ignore).type(batch_mixture.type()).to(batch_mixture.device)
            batch_mixture_pad = torch.cat([zero_pad, batch_mixture, zero_pad], -1)
        else:
            batch_mixture_pad = batch_mixture
        if target - hop > 0:
            hop_pad = torch.zeros(batch_mixture.shape[0], batch_mixture.shape[1], target-hop).type(batch_mixture.type()).to(batch_mixture.device)
            batch_mixture_pad = torch.cat([hop_pad, batch_mixture_pad, hop_pad], -1)

        skip_idx = ignore + target - hop
        zero_pad = torch.zeros(batch_mixture.shape[0], batch_mixture.shape[1], session).type(batch_mixture.type()).to(batch_mixture.device)
        num_session = (batch_mixture_pad.shape[-1] - session) // hop + 2
        all_target = torch.zeros(batch_mixture_pad.shape[0], n_tracks, batch_mixture_pad.shape[1], batch_mixture_pad.shape[2]).to(batch_mixture_pad.device)
        all_input = []
        all_segment_length = []

        for i in range(num_session):
            this_input = batch_mixture_pad[:,:,i*hop:i*hop+session]
            segment_length = this_input.shape[-1]
            if segment_length < session:
                this_input = torch.cat([this_input, zero_pad[:,:,:session-segment_length]], -1)
            all_input.append(this_input)
            all_segment_length.append(segment_length)

        all_input = torch.cat(all_input, 0)
        num_batch = num_session // batch_size
        if num_session % batch_size > 0:
            num_batch += 1
        
        for i in range(num_batch):

            this_input = all_input[i*batch_size:(i+1)*batch_size]
            actual_batch_size = this_input.shape[0]
            with torch.no_grad():
                est_target = model(this_input)
                # batch, ntrack, nch, T = est_target.shape
                # est_target = est_target.transpose(1, 2).view(batch*nch, ntrack, T)
                est_target = est_target.unsqueeze(2)
                
            for j in range(actual_batch_size):
                this_est_target = est_target[j,:,:,:all_segment_length[i*batch_size+j]][:,:,ignore:ignore+target].unsqueeze(0)
                all_target[:,:,:,ignore+(i*batch_size+j)*hop:ignore+(i*batch_size+j)*hop+target] += this_est_target # [batch, ntrack, nch, T]

        all_target = all_target[:,:,:,skip_idx:skip_idx+batch_length].contiguous() / tr_ratio

        return all_target.squeeze(0)
        
    
    def inference(self, mixture_tensor):
        all_target = self.wav_chunk_inference(self.music_pretrain, mixture_tensor) # [ntrack, nch, input_length]
        # all_target_speech = self.wav_chunk_inference(self.model_dict_speech, mixture_tensor) # [ntrack, nch, input_length]
        # all_target_effect = self.wav_chunk_inference(self.model_dict_effect, mixture_tensor) # [ntrack, nch, input_length]
        # all_target_music = self.wav_chunk_inference(self.model_dict_music, mixture_tensor, target_length=3.0, hop_length=1.5) # [ntrack, nch, input_length]

        # return all_target, all_target_speech, all_target_effect, all_target_music
        return all_target, None, None, None
