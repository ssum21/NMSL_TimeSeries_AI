import os
import sys
import json
import numpy as np

# -------------------------------------------------------------------------
# [Setup] 라이브러리 경로 설정 (절대 경로)
# -------------------------------------------------------------------------
# ★ 중요: 'core' 폴더가 들어있는 프로젝트의 최상위 경로를 여기에 적어주세요.
# 예: /mnt/sting/hjyoon/projects/agent 안에 core 폴더가 있어야 합니다.
PROJECT_ROOT_PATH = "/mnt/sting/hjyoon/projects/agent"

# 경로가 실제 존재하는지 체크
if not os.path.exists(PROJECT_ROOT_PATH):
    print(f"❌ Error: 설정한 경로가 존재하지 않습니다 -> {PROJECT_ROOT_PATH}")
    print("경로 오타가 있는지 확인해주세요.")
    sys.exit(1)

# 파이썬에게 "이 경로도 도구 상자로 써!"라고 등록
if PROJECT_ROOT_PATH not in sys.path:
    sys.path.append(PROJECT_ROOT_PATH)

# -------------------------------------------------------------------------
# 이제 core 모듈을 불러옵니다.
# -------------------------------------------------------------------------
try:
    from core.data_loader import DataLoader
except ImportError as e:
    print("❌ Error: 'core' 모듈을 찾을 수 없습니다.")
    print(f"'{PROJECT_ROOT_PATH}' 폴더 안에 진짜로 'core' 폴더가 있는지 'ls' 명령어로 확인해보세요.")
    print(f"Detail: {e}")
    sys.exit(1)

# -------------------------------------------------------------------------
# [Config] 데이터 경로 설정
# -------------------------------------------------------------------------
DATA_PATH = "/mnt/sting/hjyoon/projects/agent/data/SleepEDF/splits/default_ex_1_seed_0"

def json_default(obj):
    if isinstance(obj, np.ndarray):
        return f"<Numpy Array shape={obj.shape}>"
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    return str(obj)

def main():
    print(f"📂 Loading Data from: {DATA_PATH}")
    
    # 1. DataLoader 초기화
    if not os.path.exists(DATA_PATH):
        print("❌ Error: 데이터 경로가 존재하지 않습니다.")
        return

    dataloader = DataLoader(DATA_PATH)
    print(f"✅ DataLoader Initialized. Total Samples: {len(dataloader)}")

    # 2. Modality Info 확인
    modality_info = dataloader.get_modality_info_dict()
    print("\n" + "="*60)
    print("📌 [1] Modality Info Dictionary")
    print("="*60)
    print(json.dumps(modality_info, indent=2, default=json_default))

    # 3. 실제 샘플 데이터 확인
    print("\n" + "="*60)
    print("📌 [2] First Sample Inspection")
    print("="*60)
    
    test_sample, examples = dataloader[0]

    print(f"\n🔹 Type of test_sample: {type(test_sample)}")
    print(f"🔹 Type of examples: {type(examples)}")

    print("\n[A] test_sample Content:")
    print(json.dumps(test_sample, indent=2, default=json_default))

    print("\n[B] examples Content:")
    if isinstance(examples, list) and len(examples) > 0:
        print(f"Total Examples: {len(examples)}")
        print("First Example Structure:")
        print(json.dumps(examples[0], indent=2, default=json_default))
    else:
        print("examples:", examples)

if __name__ == "__main__":
    main()