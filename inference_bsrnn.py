from identity_separation_model_bsrnn import IdentitySeparationModel
from utility.data_utils_4track import DnR_eval
from utility.matrix import singlesrc_neg_sisdr, singlesrc_neg_snr
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch
import soundfile as sf
import os


num_gpu = torch.cuda.device_count()
# os.environ["CUDA_VISIBLE_DEVICES"] = "4"

if torch.cuda.is_available():
    torch.cuda.manual_seed(20211121)
    kwargs = {'num_workers': num_gpu*4, 'pin_memory': True}
else:
    kwargs = {}

validation_loader = DataLoader(DnR_eval(path="Process/test_list.npy"), 
                                batch_size=1, 
                                shuffle=False,
                                **kwargs)

batch_avg_sisdr = 0
batch_avg_sdr = 0
batch_avg_speech_sisdr = 0
batch_avg_speech_sdr = 0
batch_avg_effect_sisdr = 0
batch_avg_effect_sdr = 0
batch_avg_music_sisdr = 0
batch_avg_music_sdr = 0
batch_speech_sisdr = 0
batch_speech_sdr = 0
batch_effect_sisdr = 0
batch_effect_sdr = 0
batch_music_sisdr = 0
batch_music_sdr = 0
print(len(validation_loader))
for batch_idx, data in enumerate(validation_loader):
    if batch_idx != 466:
        continue
    batch_mixture, batch_source = data # mixtrue: [1, 1, T], source: [1, 3, 1, T]
    batch_mixture = batch_mixture.float().cuda()
    batch_source = batch_source.float().cuda()
    batch_source = batch_source.squeeze(2).transpose(0, 1).contiguous() # source: [3, 1, T]
    batch_size = batch_mixture.shape[0]
    model = IdentitySeparationModel()

    outputs_name = ['all_target', 'all_target_speech', 'all_target_effect', 'all_target_music']
    track_name = ['music', 'effect', 'speech']
    outputs = model.inference(batch_mixture) # outputs[0]: [3, 1, T]
    # calculate avg
    avg_sisdr = 0
    avg_sdr = 0
    os.makedirs("./audios/gt", exist_ok=True)
    os.makedirs("./audios/bsrnn", exist_ok=True)
    sf.write(f"./audios/gt/test_mixture_{batch_idx}.wav", batch_mixture.squeeze(0).squeeze(0).cpu().numpy(), 44100)
    for t in range(outputs[0].shape[0]):
        # [batch, T]
        avg_sisdr += singlesrc_neg_sisdr(outputs[0][t], batch_source[t])
        avg_sdr += singlesrc_neg_snr(outputs[0][t], batch_source[t])
        if t == 0:
            sf.write(f"./audios/bsrnn/test_music_{batch_idx}.wav", outputs[0][t].squeeze(0).cpu().numpy(), 44100)
            sf.write(f"./audios/gt/test_music_{batch_idx}.wav", batch_source[t].squeeze(0).cpu().numpy(), 44100)
            avg_music_sisdr = singlesrc_neg_sisdr(outputs[0][t], batch_source[t])
            avg_music_sdr = singlesrc_neg_snr(outputs[0][t], batch_source[t])
        if t == 1:
            sf.write(f"./audios/bsrnn/test_effect_{batch_idx}.wav", outputs[0][t].squeeze(0).cpu().numpy(), 44100)
            sf.write(f"./audios/gt/test_effect_{batch_idx}.wav", batch_source[t].squeeze(0).cpu().numpy(), 44100)
            avg_effect_sisdr = singlesrc_neg_sisdr(outputs[0][t], batch_source[t])
            avg_effect_sdr = singlesrc_neg_snr(outputs[0][t], batch_source[t])
        if t == 2:
            sf.write(f"./audios/bsrnn/test_speech_{batch_idx}.wav", outputs[0][t].squeeze(0).cpu().numpy(), 44100)
            sf.write(f"./audios/gt/test_speech_{batch_idx}.wav", batch_source[t].squeeze(0).cpu().numpy(), 44100)
            avg_speech_sisdr = singlesrc_neg_sisdr(outputs[0][t], batch_source[t])
            avg_speech_sdr = singlesrc_neg_snr(outputs[0][t], batch_source[t])
    avg_sisdr = avg_music_sisdr + avg_effect_sisdr + avg_speech_sisdr
    avg_sdr = avg_music_sdr + avg_effect_sdr + avg_speech_sdr
    # calculate speech
    # speech_sisdr = singlesrc_neg_sisdr(outputs[1][2], batch_source[2])
    # speech_sdr = singlesrc_neg_snr(outputs[1][2], batch_source[2])
    # calculate effect
    # effect_sisdr = singlesrc_neg_sisdr(outputs[2][1], batch_source[1])
    # effect_sdr = singlesrc_neg_snr(outputs[2][1], batch_source[1])
    # calculate music
    # music_sisdr = singlesrc_neg_sisdr(outputs[3][0], batch_source[0])
    # music_sdr = singlesrc_neg_snr(outputs[3][0], batch_source[0])
    print(f"batch_idx: {batch_idx}, avg_sisdr: {avg_sisdr/3}, avg_sdr: {avg_sdr/3}")
    print(f"avg_speech_sisdr: {avg_speech_sisdr}, avg_speech_sdr: {avg_speech_sdr}")
    print(f"avg_effect_sisdr: {avg_effect_sisdr}, avg_effect_sdr: {avg_effect_sdr}")
    print(f"avg_music_sisdr: {avg_music_sisdr}, avg_music_sdr: {avg_music_sdr}")
    # print(f"speech_sisdr: {speech_sisdr}, speech_sdr: {speech_sdr}")
    # print(f"effect_sisdr: {effect_sisdr}, effect_sdr: {effect_sdr}")
    # print(f"music_sisdr: {music_sisdr}, music_sdr: {music_sdr}")
    batch_avg_sisdr += avg_sisdr/3
    batch_avg_sdr += avg_sdr/3
    batch_avg_speech_sisdr += avg_speech_sisdr
    batch_avg_speech_sdr += avg_speech_sdr
    batch_avg_effect_sisdr += avg_effect_sisdr
    batch_avg_effect_sdr += avg_effect_sdr
    batch_avg_music_sisdr += avg_music_sisdr
    batch_avg_music_sdr += avg_music_sdr
    # batch_speech_sisdr += speech_sisdr
    # batch_speech_sdr += speech_sdr
    # batch_effect_sisdr += effect_sisdr
    # batch_effect_sdr += effect_sdr
    # batch_music_sisdr += music_sisdr
    # batch_music_sdr += music_sdr
print(f"batch_avg_sisdr: {batch_avg_sisdr/len(validation_loader)}, batch_avg_sdr: {batch_avg_sdr/len(validation_loader)}")
print(f"batch_avg_speech_sisdr: {batch_avg_speech_sisdr/len(validation_loader)}, batch_avg_speech_sdr: {batch_avg_speech_sdr/len(validation_loader)}")
print(f"batch_avg_effect_sisdr: {batch_avg_effect_sisdr/len(validation_loader)}, batch_avg_effect_sdr: {batch_avg_effect_sdr/len(validation_loader)}")
print(f"batch_avg_music_sisdr: {batch_avg_music_sisdr/len(validation_loader)}, batch_avg_music_sdr: {batch_avg_music_sdr/len(validation_loader)}")
# print(f"batch_speech_sisdr: {batch_speech_sisdr/len(validation_loader)}, batch_speech_sdr: {batch_speech_sdr/len(validation_loader)}")
# print(f"batch_effect_sisdr: {batch_effect_sisdr/len(validation_loader)}, batch_effect_sdr: {batch_effect_sdr/len(validation_loader)}")
# print(f"batch_music_sisdr: {batch_music_sisdr/len(validation_loader)}, batch_music_sdr: {batch_music_sdr/len(validation_loader)}")
    
    