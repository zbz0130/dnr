import h5py
import os
import h5py
from tqdm import tqdm
import numpy as np
import soundfile as sf

info_dir = 'Process/test_info/music.npy'
save_dir = "Process/test_datas"
os.makedirs(save_dir, exist_ok=True)
info_data = np.load(info_dir, allow_pickle=True).item()
cnt = 1
sr = 44100
for (_, key) in tqdm(enumerate(info_data.keys())):
    dataset_name = os.path.join(save_dir, 'sample'+str(cnt)+'.hdf5')
    dataset = h5py.File(dataset_name, 'a')
    # import pdb; pdb.set_trace()
    music_data = 0
    for i in range(len(info_data[key])):
        y, _ = sf.read(info_data[key][i])
        music_data += y
    time_length = music_data.shape[0]
    dataset.create_dataset("music", shape=(time_length), dtype=float)
    dataset["music"][:] = np.asarray(music_data)
    
    sfx_data = 0
    for i in range(len(info_data[key])):
        y, _ = sf.read(info_data[key][i].replace("/apdcephfs/share_1316500/jusperli/DnR_Clean_Raw_Datas", "/apdcephfs/private_jusperli/DnR-dataset/dnr_v2").replace("music.wav", "sfx.wav"))
        # import pdb; pdb.set_trace()
        sfx_data += y
    time_length = sfx_data.shape[0]
    dataset.create_dataset("sfx", shape=(time_length), dtype=float)
    dataset["sfx"][:] = np.asarray(sfx_data)
    
    speech_data = 0
    for i in range(len(info_data[key])):
        y, _ = sf.read(info_data[key][i].replace("music.wav", "speech.wav"))
        # import pdb; pdb.set_trace()
        speech_data += y
    time_length = speech_data.shape[0]
    dataset.create_dataset("speech", shape=(time_length), dtype=float)
    dataset["speech"][:] = np.asarray(speech_data)
    
    cnt += 1
    dataset.close()