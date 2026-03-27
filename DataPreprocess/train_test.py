import os
import numpy as np


root = "/home/likai/ssd3/dnr-separation/Process/test_datas"
save_dir = "Process"
os.makedirs(save_dir, exist_ok=True)

data_list = []
file_lists = os.listdir(root)
for item in file_lists:
    data_list.append(os.path.join(root, item))

np.save(os.path.join(save_dir, 'test_list'), data_list)

# root = "/apdcephfs/share_1316500/jusperli/Unprocessed_effect_DnR_Clean_Raw_Datas/train_data"
# save_dir = "/apdcephfs/private_jusperli/music_separation_v2/datas/unprocessed_effect_dnr_clean_lists"
# os.makedirs(save_dir, exist_ok=True)

# data_list = []
# file_lists = os.listdir(root)
# for item in file_lists:
#     data_list.append(os.path.join(root, item))

# file_lists = os.listdir("/apdcephfs/share_1316500/jusperli/Unprocessed_effect_DnR_Clean_Raw_Datas/val_data")
# for item in file_lists:
#     data_list.append(os.path.join("/apdcephfs/share_1316500/jusperli/Unprocessed_effect_DnR_Clean_Raw_Datas/val_data", item))

# np.save(os.path.join(save_dir, 'train_val_list'), data_list)