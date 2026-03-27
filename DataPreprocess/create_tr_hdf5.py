import h5py
import os
import h5py
from tqdm import tqdm

root = "/home/likai/data/DnrProcess/val_hdf5"
filepaths = os.listdir("/home/likai/data/DnrProcess/val_hdf5/speech")
save_dir = "/home/likai/data/DnrProcess/val_data"
os.makedirs(save_dir, exist_ok=True)
for item in tqdm(filepaths):
    if os.path.exists(os.path.join(root, "music", item)) and os.path.exists(os.path.join(root, "speech", item)) and os.path.exists(os.path.join(root, "sfx", item)):
        music_vad = h5py.File(os.path.join(root, "music", item), 'r')
        speech_vad = h5py.File(os.path.join(root, "speech", item), 'r')
        sfx_vad = h5py.File(os.path.join(root, "sfx", item), 'r')
        dataset_name = os.path.join(save_dir, item)
        datasets = h5py.File(dataset_name, 'a')
        # import pdb; pdb.set_trace()
        # vocal
        datasets.create_dataset("music_VAD", shape=music_vad["data"].shape, dtype=float)
        datasets["music_VAD"][:] = music_vad["data"][:]
        # drum
        datasets.create_dataset("speech_VAD", shape=speech_vad["data"].shape, dtype=float)
        datasets["speech_VAD"][:] = speech_vad["data"][:]
        # bass
        datasets.create_dataset("sfx_VAD", shape=sfx_vad["data"].shape, dtype=float)
        datasets["sfx_VAD"][:] = sfx_vad["data"][:]
        datasets.close()
        os.remove(os.path.join(root, "music", item))
        os.remove(os.path.join(root, "speech", item))
        os.remove(os.path.join(root, "sfx", item))
    else:
        print("No find: ", item)
    