import os
import numpy as np
import yaml
from tqdm import tqdm

song_dir = '../../data3/dnr/DnR_Clean_Raw_Datas/tt'

data_name = []
for (dirpath, dirnames, filenames) in os.walk(song_dir):
    for file in filenames:
        if '.wav' in file:
            data_name.append(os.path.join(dirpath, file))

data_name = sorted(data_name)
print(len(data_name))

music = {}
sfx = {}
speech = {}

music_cnt = 0
sfx_cnt = 0
speech_cnt = 0

for i in tqdm(range(len(data_name))):
    song_name = os.path.basename(data_name[i].split('/')[-2])
    # print(data_name[i], song_name)
    if song_name not in music.keys():
        music[song_name] = []
        sfx[song_name] = []
        speech[song_name] = []
    if 'music' in data_name[i]:
        music[song_name].append(data_name[i])
        music_cnt += 1
    elif 'sfx' in data_name[i]:
        sfx[song_name].append(data_name[i].replace("/apdcephfs/share_1316500/jusperli/DnR_Clean_Raw_Datas", "/apdcephfs/private_jusperli/DnR-dataset/dnr_v2"))
        # import pdb; pdb.set_trace()
        sfx_cnt += 1
    elif 'speech' in data_name[i]:
        speech[song_name].append(data_name[i])
        speech_cnt += 1

print(len(music), len(sfx), len(speech))
print(music_cnt, sfx_cnt, speech_cnt)

save_dir = './Process/test_info'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
np.save(os.path.join(save_dir, 'music'), music)
np.save(os.path.join(save_dir, 'sfx'), sfx)
np.save(os.path.join(save_dir, 'speech'), speech)
print(music)