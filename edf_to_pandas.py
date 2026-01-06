import os
import mne
import pandas as pd

base_path = '/mnt/sting/hjyoon/projects/bymyeyes/dataset/SleepEDF/raw/sleep-edf-database-expanded-1.0.0/sleep-cassette'
target_file = 'SC4001E0-PSG.edf'
full_path = os.path.join(base_path, target_file)

print(f"📂 Loading file from: {full_path}")

try:
    raw = mne.io.read_raw_edf(full_path, preload=True, verbose=False)
    print("✅ EDF file loaded successfully!")
except FileNotFoundError:
    print("❌ Error: 파일을 찾을 수 없습니다. 경로를 다시 확인해주세요.")
    exit()

print("\n[Data Info]")
print(raw.info)
print(f"Sampling Rate: {raw.info['sfreq']} Hz")
print(f"Channel Names: {raw.ch_names}")

df = raw.to_data_frame()

print("\n[DataFrame Head]")
print(df.head())
