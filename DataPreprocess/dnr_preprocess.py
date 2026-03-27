import os
import numpy as np
from tqdm import tqdm
import soundfile as sf
import h5py

info_dir = 'Process/val_info'

info_list = []
for (dirpath, dirnames, filenames) in os.walk(info_dir):
    for file in filenames:
        if '.npy' in file:
            info_list.append(os.path.join(dirpath, file))

info_list = sorted(info_list)
print(len(info_list))

# VAD
def VAD(x, sr=44100, win=441, session_length=6):
    # x shape: (T, 2)
    # VAD
    x_len = x.shape[0] // sr * sr
    x = x[:x_len]
    x_p = x.reshape(-1, win)
    x_pow = np.sum(np.power(x_p, 2), (1)).reshape(-1,)
    # skip all silent segments when calculating threshold
    x_valid_pow = x_pow[x_pow > 1e-3]
    if len(x_valid_pow) > 0:
        threshold = np.quantile(x_valid_pow, 0.15)
        valid_segment = []

        num_session = (x_len - sr * session_length) // (sr * session_length // 2)

        for s in range(num_session):
            this_segment = x[s * sr * session_length // 2:s * sr * session_length // 2 + sr * session_length]
            this_segment_pow = this_segment.reshape(-1, win)
            this_segment_pow = np.sum(np.power(this_segment_pow, 2), (1)).reshape(-1,)
            pow_ratio = np.sum(this_segment_pow > threshold) / len(this_segment_pow)
            if pow_ratio > 0.5:
                valid_segment.append(this_segment)

        return valid_segment
    else:
        return []

# write to hdf5
for k in range(len(info_list)):

    info = info_list[k]
    data_type = os.path.basename(info).rstrip('.npy')
    print(data_type)

    save_dir = os.path.join('/home/likai/data/DnrProcess/val_hdf5', data_type)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    session_length = 9
    sr = 44100

    info_data = np.load(info, allow_pickle=True).item()
    cnt = 1
    for (_, key) in tqdm(enumerate(info_data.keys())):
        if len(info_data[key]) > 0:
            dataset_name = os.path.join(save_dir, 'sample'+str(cnt)+'.hdf5')
            dataset = h5py.File(dataset_name, 'a')

            all_y = 0
            for i in range(len(info_data[key])):
                y, _ = sf.read(info_data[key][i])
                all_y += y
            
            valid_y = VAD(all_y, session_length=session_length)
            if len(valid_y) > 0:
                # import pdb; pdb.set_trace()
                dataset.create_dataset("data", shape=(len(valid_y), sr * session_length), dtype=float)

                for s in range(len(valid_y)):
                    dataset["data"][s,:] = np.asarray(valid_y[s])

                cnt += 1
            else:
                print("No audio !!")