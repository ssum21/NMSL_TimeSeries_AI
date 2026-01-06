"""
Sleep-EDF Expanded -> Chronos 입력 포맷(Parquet) 변환 스크립트
Spec: Single Channel (EEG Fpz-Cz), Batch Saving, Multiprocessing
"""

import os
import json
import glob
import numpy as np
import pandas as pd
import mne
from mne.io import read_raw_edf
from datetime import timedelta
from multiprocessing import Pool
from fire import Fire
from tqdm import tqdm
import warnings

# MNE의 불필요한 경고 메시지 차단
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# [Configuration] 사용자 환경 맞춤 설정
# =========================================================
# 1. 원본 데이터 경로
SLEEPEDF_PATH = "/mnt/sting/hjyoon/projects/bymyeyes/dataset/SleepEDF/raw/sleep-edf-database-expanded-1.0.0/sleep-cassette/"

# 2. 저장할 경로 (현재 폴더의 processed_chronos 폴더)
OUT_DIR = "/mnt/sting/ssum/SleepEDF_chronos2"

# 3. 타겟 채널 (단일 채널 집중)
TARGET_CHANNEL_NAME = "EEG Fpz-Cz"

# 4. 데이터 스펙
EPOCH_SEC_SIZE = 30
SAMPLING_RATE = 100
SEQUENCE_LENGTH = EPOCH_SEC_SIZE * SAMPLING_RATE  # 3000 samples

# 5. 라벨 매핑 (Sleep Stage)
ann2label = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3, # Sleep-EDF 표준: 3, 4를 N3로 통합
    "Sleep stage R": 4,
    "Sleep stage ?": 5,
    "Movement time": 5,
}
W = 0  # Wake Label

def normalize_zscore(data):
    """Z-score 정규화 (Mean 0, Std 1)"""
    mean = np.mean(data)
    std = np.std(data)
    if std == 0:
        return data - mean
    return (data - mean) / std

def preprocess_single_file(file_pair):
    """
    개별 파일 처리 함수 (Worker Process에서 실행됨)
    """
    psg_path, ann_path = file_pair
    file_name = os.path.basename(psg_path)
    
    try:
        # 1. PSG 데이터 로드
        # preload=True: 메모리에 로드 (속도 향상)
        # stim_channel=None: 불필요한 채널 로드 방지
        raw = read_raw_edf(psg_path, preload=True, stim_channel=None, verbose=False)
        
        # 2. 채널 선택 (EEG Fpz-Cz 하나만)
        # 파일마다 'EEG Fpz-Cz' 혹은 'EEG Fpz-Cz ' 처럼 공백이 다를 수 있어 처리
        target_ch = None
        for ch in raw.ch_names:
            if TARGET_CHANNEL_NAME.replace(" ", "") in ch.replace(" ", ""):
                target_ch = ch
                break
        
        if target_ch is None:
            return None # 해당 채널이 없으면 스킵
            
        raw.pick([target_ch])

        # 3. Annotation(라벨) 로드 및 병합
        annot = mne.read_annotations(ann_path)
        raw.set_annotations(annot, emit_warning=False)

        # 4. Event 추출 (Sleep Stage만, UNKNOWN 제외 가능)
        events, event_id_map = mne.events_from_annotations(
            raw, 
            event_id={k: v for k, v in ann2label.items() if v != 5}, 
            chunk_duration=EPOCH_SEC_SIZE,
            verbose=False
        )

        # 5. Epoching (30초 단위 자르기)
        epochs = mne.Epochs(
            raw, 
            events, 
            event_id=event_id_map, 
            tmin=0, 
            tmax=EPOCH_SEC_SIZE - (1/SAMPLING_RATE),
            baseline=None, 
            preload=True,
            verbose=False
        )

        if len(epochs) == 0:
            return None

        # 데이터 추출: (N_epochs, 1, 3000)
        data = epochs.get_data(copy=True)
        labels = epochs.events[:, 2]

        # 6. Wake Trimming (앞뒤의 너무 긴 Wake 구간 제거)
        # 학습 효율을 위해 수면 전후 30분(60 epoch) 정도의 Wake만 남김
        w_edge_epochs = 60 
        nw_idx = np.where(labels != W)[0] # Wake가 아닌 인덱스들

        if len(nw_idx) > 0:
            start_idx = max(0, nw_idx[0] - w_edge_epochs)
            end_idx = min(len(labels), nw_idx[-1] + w_edge_epochs + 1)
            
            data = data[start_idx:end_idx]
            labels = labels[start_idx:end_idx]
            # timestamp 계산을 위해 events도 잘라야 함 (옵션)
            onset_samples = epochs.events[start_idx:end_idx, 0]
        else:
            # 수면이 아예 없는 파일은 그대로 쓰거나 스킵
            onset_samples = epochs.events[:, 0]

        # 7. 타임스탬프 계산 (Chronos 필수)
        # 측정 시작 시간
        meas_date = raw.info['meas_date']
        if meas_date is None:
            start_dt = pd.Timestamp("2000-01-01")
        else:
            start_dt = pd.Timestamp(meas_date).tz_localize(None)
            
        # 각 Epoch의 시작 시간
        epoch_start_times = [start_dt + timedelta(seconds=s / raw.info['sfreq']) for s in onset_samples]

        # 8. Chronos 포맷(Long format)으로 변환
        # item_id: 파일명에서 추출 (ex: SC4001E0)
        item_id = file_name.split('-')[0]
        
        df_list = []
        time_step = pd.Timedelta(seconds=1/SAMPLING_RATE) # 0.01초 (10ms)
        
        # Epoch 단위 반복 -> DataFrame 생성
        # (주의: 너무 긴 루프는 느리므로, numpy로 펴서 생성)
        
        # (N_epochs, 3000) 형태로 Flatten
        flat_data = data[:, 0, :].flatten() # Channel 0
        
        # 전체 길이만큼의 Timestamp 생성
        # 이 부분은 Epoch가 연속적이지 않을 수 있으므로(Trim 등으로 인해), Epoch별로 생성해서 합치는게 안전함
        
        total_timestamps = []
        for start_t in epoch_start_times:
            # 3000개의 타임스탬프 생성
            ts = pd.date_range(start=start_t, periods=SEQUENCE_LENGTH, freq='10ms')
            total_timestamps.append(ts)
            
        flat_timestamps = np.concatenate(total_timestamps)
        
        # Z-score Normalization (전체 데이터에 대해 수행하거나 Epoch별로 수행)
        # 여기서는 전체 데이터에 대해 수행
        flat_data = normalize_zscore(flat_data)
        
        # DataFrame 생성
        df = pd.DataFrame({
            "item_id": item_id,
            "timestamp": flat_timestamps,
            "target": flat_data
        })
        
        # 메타데이터 (어떤 구간이 어떤 Sleep Stage인지)는 별도 관리하거나 
        # 타겟에 포함시키지 않음 (Chronos는 시계열 예측/임베딩 모델이므로)
        
        return df, {"item_id": item_id, "labels": labels.tolist()}

    except Exception as e:
        print(f"❌ Error in {file_name}: {e}")
        return None

def main(
    input_dir=SLEEPEDF_PATH, 
    output_dir=OUT_DIR, 
    num_workers=8, # CPU 코어 수에 맞춰 조절 (RAM 부족시 줄일 것)
    batch_size=5   # 몇 개의 파일마다 저장할지
):
    os.makedirs(output_dir, exist_ok=True)
        # 1. 파일 리스트업
    psg_files = sorted(glob.glob(os.path.join(input_dir, "*PSG.edf")))
    hyp_files = sorted(glob.glob(os.path.join(input_dir, "*Hypnogram.edf")))
    
    print(f"📂 Searching in: {input_dir}")
    print(f"   - Found {len(psg_files)} PSG files")
    print(f"   - Found {len(hyp_files)} Hypnogram files")

    # [핵심 수정] 앞 6글자(SCxxxx)만 비교하여 매칭
    file_pairs = []
    
    # PSG 파일을 기준으로 순회
    for psg in psg_files:
        psg_basename = os.path.basename(psg) # 예: SC4622E0-PSG.edf
        
        # Key: 앞 6글자 추출 (예: SC4622) -> Subject와 Night를 식별
        pair_key = psg_basename[:6]
        
        # Hypnogram 리스트에서 같은 Key(SC4622)로 시작하는 파일 찾기
        # 예: SC4622EJ-Hypnogram.edf 가 찾아짐
        match = [h for h in hyp_files if os.path.basename(h).startswith(pair_key)]
        
        if match:
            # (PSG 경로, Hypnogram 경로) 튜플 저장
            file_pairs.append((psg, match[0]))
        else:
            print(f"⚠️ Unmatched PSG: {psg_basename} (No matching Hypnogram starting with {pair_key})")

    print(f"🔍 Valid Pairs Matches: {len(file_pairs)}")
    
    # 매칭 결과 검증 (첫 번째 쌍 보여주기)
    if len(file_pairs) > 0:
        p_name = os.path.basename(file_pairs[0][0])
        h_name = os.path.basename(file_pairs[0][1])
        print(f"   Example Pair: [{p_name}] <---> [{h_name}]")
    else:
        print("❌ Error: 매칭된 파일이 없습니다. 파일명을 다시 확인해주세요.")
        return

    # 2. 병렬 처리 시작
    buffer_df = []
    metadata = []
    
    with Pool(num_workers) as pool:
        # imap_unordered: 끝나는 순서대로 결과 반환
        iterator = pool.imap_unordered(preprocess_single_file, file_pairs)
        
        part_idx = 0
        for result in tqdm(iterator, total=len(file_pairs), desc="Processing"):
            if result is None:
                continue
                
            df, meta = result
            buffer_df.append(df)
            metadata.append(meta)
            
            # Batch Save: 메모리 보호를 위해 일정 개수가 차면 저장
            if len(buffer_df) >= batch_size:
                save_path = os.path.join(output_dir, f"train_part_{part_idx}.parquet")
                
                # DataFrame 합치기
                full_df = pd.concat(buffer_df, ignore_index=True)
                
                # Parquet 저장 (Snappy 압축)
                full_df.to_parquet(save_path, index=False, engine='pyarrow', compression='snappy')
                
                # 버퍼 비우기
                buffer_df = []
                part_idx += 1
                
    # 남은 데이터 저장
    if buffer_df:
        save_path = os.path.join(output_dir, f"train_part_{part_idx}.parquet")
        full_df = pd.concat(buffer_df, ignore_index=True)
        full_df.to_parquet(save_path, index=False, engine='pyarrow', compression='snappy')

    # 메타데이터(라벨 정보) 저장
    with open(os.path.join(output_dir, "metadata_labels.json"), "w") as f:
        json.dump(metadata, f)
        
    print(f"\n✅ All Done! Processed data saved to: {output_dir}")

if __name__ == "__main__":
    Fire(main)