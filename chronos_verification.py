#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#!pip install pandas numpy matplotlib torch transformers accelerate
#!pip install git+https://github.com/amazon-science/chronos-forecasting.git

import os
import json
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from chronos import ChronosPipeline

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Using device: {device}")


# In[11]:


# ---------------------------------------------------------
# 1. 데이터 로드 및 테스트
# ---------------------------------------------------------
data_dir = "/mnt/sting/ssum/SleepEDF_chronos2"
parquet_file = os.path.join(data_dir, "train_part_0.parquet")
meta_file = os.path.join(data_dir, "metadata_labels.json")

print(f"Loading: {parquet_file}")
df = pd.read_parquet(parquet_file)

print(f"Data Shape: {df.shape}")
print(df.head())

# ---------------------------------------------------------
# 2. 메타데이터 확인
# ---------------------------------------------------------
with open(meta_file, 'r') as f:
    metadata = json.load(f)
print(f"\nExample Metadata (User ID): {metadata[0]['item_id']}")
print(f"Labels length: {len(metadata[0]['labels'])}")

# ---------------------------------------------------------
# 3. EEG 신호 시각화_무작위 30초 샘플
# ---------------------------------------------------------
# 특정 유저(item_id)의 데이터만 필터링
sample_id = df['item_id'].unique()[0]
sample_df = df[df['item_id'] == sample_id].sort_values('timestamp')

# 30초 (100Hz * 30s = 3000 points) 구간 자르기
start_idx = 3000 * 5  # 5번째 에폭 정도 위치
end_idx = start_idx + 3000
segment = sample_df.iloc[start_idx:end_idx]

plt.figure(figsize=(15, 4))
plt.plot(segment['timestamp'], segment['target'], label='EEG Fpz-Cz', color='navy', linewidth=0.8)
plt.title(f"Sample EEG Signal (User: {sample_id})")
plt.xlabel("Time")
plt.ylabel("Z-Score Normalized Value")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()


# In[14]:


# ---------------------------------------------------------
# 4. 모델 로드 (Chronos v1 - T5 Small)
# ---------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
pipeline = ChronosPipeline.from_pretrained(
    "amazon/chronos-t5-small",
    device_map=device,
    torch_dtype=torch.bfloat16,
)
print(f"🤖 Chronos Model Loaded on {device}!")
# ---------------------------------------------------------
# 5. 데이터 준비 (Context)
# ---------------------------------------------------------
# 중요: 토큰화(Tokenization) 단계에서는 데이터를 CPU에 둡니다.
# Chronos Tokenizer가 내부적으로 CPU 연산을 수행하기 때문입니다.

if 'segment' not in locals():
    # 테스트용 데이터
    dummy_data = np.sin(np.linspace(0, 100, 3000)) + np.random.normal(0, 0.1, 3000)
    # ★ 여기서 .to(device)를 하지 않습니다! (CPU Tensor 유지)
    context_tensor_cpu = torch.tensor(dummy_data, dtype=torch.float32).unsqueeze(0)
else:
    # ★ 여기서 .to(device)를 하지 않습니다! (CPU Tensor 유지)
    context_tensor_cpu = torch.tensor(segment['target'].values, dtype=torch.float32).unsqueeze(0)

print(f"📥 Input Context Shape (CPU): {context_tensor_cpu.shape}")

# ---------------------------------------------------------
# 6. 임베딩(Embedding) 추출
# ---------------------------------------------------------
with torch.no_grad():

    # 1. 토큰화 (Tokenization) - CPU에서 수행
    # CPU 텐서를 넣으면 에러 없이 토큰화가 진행됩니다.
    input_ids, attention_mask, scale = pipeline.tokenizer.context_input_transform(
        context_tensor_cpu
    )

    # 2. GPU로 이동 (★핵심★)
    # 토큰화가 끝난 결과물(정수 ID)을 이제 모델이 있는 GPU로 보냅니다.
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    print(f"🎫 Tokenized IDs Shape: {input_ids.shape}") 

    # 3. 인코딩 (Encoder) - GPU에서 수행
    # 모델은 device_map="cuda"로 로드했으므로 GPU 입력을 받습니다.
    encoder_output = pipeline.model.encode(
        input_ids=input_ids,
        attention_mask=attention_mask
    )

    if isinstance(encoder_output, tuple):
        embeddings = encoder_output[0]
    else:
        embeddings = encoder_output

print(f"✨ Extracted Embedding Shape: {embeddings.shape}")
# # ---------------------------------------------------------
# 7. (검증용) Forecasting 테스트
# ---------------------------------------------------------
# pipeline.predict 내부에서도 Tokenizer가 작동합니다.
# 따라서 여기에도 반드시 'CPU 텐서'를 넣어줘야 에러가 안 납니다.

print("🔮 Forecasting 시작 (CPU Tensor 입력)...")

forecast = pipeline.predict(
    context_tensor_cpu,  # <--- ★ 여기가 핵심 수정 포인트입니다!
    prediction_length=100,
    num_samples=20,
)

print(f"✅ Forecast Shape: {forecast.shape}")

# ---------------------------------------------------------
# 7. 결과 시각화
# ---------------------------------------------------------
# 예측 결과(GPU 텐서)를 CPU로 가져와서 numpy로 변환 후 그립니다.
low, median, high = np.quantile(forecast[0].cpu().numpy(), [0.1, 0.5, 0.9], axis=0)

plt.figure(figsize=(10, 4))
# 원본 데이터 뒷부분 조금만 같이 그리기 (마지막 100포인트)
plt.plot(np.arange(-100, 0), context_tensor_cpu[0, -100:].numpy(), label="History", color="black", alpha=0.5)
# 예측 데이터 그리기
plt.plot(np.arange(100), median, label="Prediction (Median)", color="red")
plt.fill_between(np.arange(100), low, high, color="red", alpha=0.2, label="80% CI")

plt.title("Sanity Check: Forecasting (Next 1 sec)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlabel("Time Step")
plt.show()


# In[20]:


import os
import glob
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from chronos import ChronosPipeline

# ==========================================
# 설정
# ==========================================
DATA_DIR = "/mnt/sting/ssum/SleepEDF_chronos2"
SAVE_DIR = "./embeddings"
os.makedirs(SAVE_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64
SEQ_LEN = 3000  # 30초 * 100Hz

# ==========================================
# 8. 모델 로드
# ==========================================
print(f"🤖 Loading Chronos model on {device}...")
pipeline = ChronosPipeline.from_pretrained(
    "amazon/chronos-t5-small",
    device_map=device,
    torch_dtype=torch.bfloat16,
)

def get_embeddings_from_tensor(tensor_cpu):
    """(Batch, 3000) 형태의 텐서를 받아 임베딩 반환"""
    dataset = torch.utils.data.TensorDataset(tensor_cpu)
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    emb_list = []

    with torch.no_grad():
        for (batch_x,) in loader:
            # 1. Tokenize (CPU에서 수행)
            input_ids, attention_mask, scale = pipeline.tokenizer.context_input_transform(batch_x)

            # 2. GPU 이동
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            # 3. Encode (GPU)
            embeddings = pipeline.model.encode(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            if isinstance(embeddings, tuple):
                embeddings = embeddings[0]

            # 4. Pooling (Mean) -> (Batch, 512)
            pooled = torch.mean(embeddings, dim=1)

            # [핵심 수정] bfloat16 -> float32로 변환 후 numpy 변환
            # .float()를 추가하여 numpy 호환성 확보
            emb_list.append(pooled.float().cpu().numpy())

    return np.concatenate(emb_list, axis=0)

# ==========================================
# 9. 전체 파일 순회 및 변환
# ==========================================
parquet_files = sorted(glob.glob(os.path.join(DATA_DIR, "train_part_*.parquet")))
print(f"📂 Found {len(parquet_files)} files to process.")

# 파일 단위 반복
for fpath in tqdm(parquet_files, desc="Extracting Embeddings"):
    try:
        df = pd.read_parquet(fpath)

        # 결과 저장용 리스트
        file_embeddings = []
        file_ids = []

        # item_id(사람) 별로 그룹핑하여 처리
        for item_id, group in df.groupby("item_id"):
            # 1. 해당 사람의 전체 시계열 데이터 추출 (1D array)
            target_values = group['target'].values

            # 2. (N_epochs, 3000) 형태로 복원 (Reshape)
            num_epochs = len(target_values) // SEQ_LEN
            if num_epochs == 0:
                continue

            # 딱 떨어지게 자르기
            reshaped_data = target_values[:num_epochs * SEQ_LEN].reshape(num_epochs, SEQ_LEN)

            # 3. 텐서 변환 (CPU)
            tensor_cpu = torch.tensor(reshaped_data, dtype=torch.float32)

            # 4. 임베딩 추출 함수 호출
            embs = get_embeddings_from_tensor(tensor_cpu)

            file_embeddings.append(embs)

            # 메타데이터 생성
            ids = [f"{item_id}_ep{i}" for i in range(num_epochs)]
            file_ids.append(np.array(ids))

        if not file_embeddings:
            continue

        # 5. 파일 단위 저장
        final_embeddings = np.concatenate(file_embeddings, axis=0)
        final_ids = np.concatenate(file_ids, axis=0)

        fname = os.path.basename(fpath).replace('.parquet', '_emb.npy')

        np.save(os.path.join(SAVE_DIR, fname), final_embeddings)
        np.save(os.path.join(SAVE_DIR, fname.replace('_emb.npy', '_ids.npy')), final_ids)

    except Exception as e:
        print(f"❌ Error processing {fpath}: {e}")

print("✅ All embeddings extracted and saved correctly!")


# In[21]:


import torch
import numpy as np
import os
import glob
import pandas as pd

# 1. 저장된 임베딩 로드
EMB_DIR = "./embeddings"
emb_files = sorted(glob.glob(os.path.join(EMB_DIR, "*_emb.npy")))
id_files = sorted(glob.glob(os.path.join(EMB_DIR, "*_ids.npy")))

# 전체 데이터를 메모리에 로드 (데이터가 아주 크면 Lazy Loading 고려)
print("📂 Loading all embeddings...")
all_embs = []
all_ids = []

for ef, idf in zip(emb_files, id_files):
    all_embs.append(np.load(ef))
    all_ids.append(np.load(idf))

X = np.concatenate(all_embs, axis=0) # (Total_Samples, 512)
Ids = np.concatenate(all_ids, axis=0)

print(f"📊 Total Vectors: {X.shape}, Total IDs: {Ids.shape}")

# 2. Source vs Target 분리
# 예: SC4001 유저를 Target으로, 나머지를 Source로 가정
target_user_prefix = "SC4001"
target_indices = [i for i, uid in enumerate(Ids) if str(uid).startswith(target_user_prefix)]
source_indices = [i for i, uid in enumerate(Ids) if not str(uid).startswith(target_user_prefix)]

print(f"🎯 Target User ({target_user_prefix}) Samples: {len(target_indices)}")
print(f"📚 Source Pool Samples: {len(source_indices)}")

# 3. 유사도 검색 (Cosine Similarity)
# Target의 첫 번째 샘플(Anchor)을 가져옴
anchor_idx = target_indices[0]
anchor_vec = X[anchor_idx] # (512,)

# Source 전체와 비교
# Cosine Sim = (A . B) / (|A| * |B|)
source_vecs = X[source_indices] # (N, 512)

# Numpy로 코사인 유사도 계산
norm_anchor = np.linalg.norm(anchor_vec)
norm_source = np.linalg.norm(source_vecs, axis=1)
dot_products = np.dot(source_vecs, anchor_vec)

similarities = dot_products / (norm_source * norm_anchor + 1e-8)

# 4. Top-K 찾기
k = 3
top_k_indices = np.argsort(similarities)[::-1][:k]

print(f"\n🔎 Top-{k} Similar Examples for Target Sample {anchor_idx}:")
for rank, idx in enumerate(top_k_indices):
    real_idx = source_indices[idx]
    score = similarities[idx]
    found_id = Ids[real_idx]
    print(f"Rank {rank+1}: User {found_id} (Score: {score:.4f})")

# 여기서 나온 'found_id'와 데이터 인덱스를 가지고 
# 원본 데이터를 꺼내오면 그게 바로 Personalized In-context Example이 됩니다.


# In[23]:


import os
import glob
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE

# ==========================================
# 1. 데이터 로드 (Embeddings & Metadata)
# ==========================================
EMB_DIR = "./embeddings"  # 임베딩 저장 경로
META_PATH = "/mnt/sting/ssum/SleepEDF_chronos2/metadata_labels.json" # 라벨 메타데이터 경로

# 파일 리스트 가져오기
emb_files = sorted(glob.glob(os.path.join(EMB_DIR, "*_emb.npy")))
id_files = sorted(glob.glob(os.path.join(EMB_DIR, "*_ids.npy")))

print("📂 Loading data...")

# (1) 라벨 사전 로드 (Sleep Stage 정보)
with open(META_PATH, 'r') as f:
    meta_list = json.load(f)
    # 검색 속도를 위해 Dict로 변환: {'SC4001E0': [0, 0, 1, 2...], ...}
    label_map = {item['item_id']: item['labels'] for item in meta_list}

# (2) 임베딩 및 ID 로드 (메모리 문제로 일부만 로드하거나 전체 로드 후 샘플링)
# 여기서는 편의상 앞쪽 5개 파일만 로드해서 테스트해보겠습니다.
# 전체를 보고 싶으면 슬라이싱 [:5]를 제거하세요.
target_emb_files = emb_files[:10] 
target_id_files = id_files[:10]

X_list = []
id_list = []

for ef, idf in zip(target_emb_files, target_id_files):
    X_list.append(np.load(ef))
    id_list.append(np.load(idf))

X_all = np.concatenate(X_list, axis=0)
ids_all = np.concatenate(id_list, axis=0)

print(f"📊 Loaded Data Shape: {X_all.shape}")

# ==========================================
# 2. 라벨 매핑 & 샘플링
# ==========================================
# 각 임베딩(Epoch)에 해당하는 수면 단계(Label) 찾기
y_labels = []
subjects = []

sleep_stage_map = {0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM", 5: "Unknown"}

for sample_id in ids_all:
    # sample_id 예시: "SC4001E0_ep15"
    parts = sample_id.split('_ep')
    subject_id = parts[0]
    epoch_idx = int(parts[1])

    # Subject ID 추출 (SC4001)
    subjects.append(subject_id[:6]) 

    # Sleep Stage Label 추출
    if subject_id in label_map:
        try:
            stage_num = label_map[subject_id][epoch_idx]
            y_labels.append(sleep_stage_map.get(stage_num, "Unknown"))
        except IndexError:
            y_labels.append("Unknown")
    else:
        y_labels.append("Unknown")

# 데이터가 너무 많으면 t-SNE가 오래 걸리므로 랜덤 샘플링 (N=3000)
N_SAMPLES = 3000
if len(X_all) > N_SAMPLES:

    indices = np.random.choice(len(X_all), N_SAMPLES, replace=False)
    X_sample = X_all[indices]
    y_sample = np.array(y_labels)[indices]
    subj_sample = np.array(subjects)[indices]
else:
    X_sample = X_all
    y_sample = np.array(y_labels)
    subj_sample = np.array(subjects)

print(f"🎲 t-SNE Sampling: {len(X_sample)} points")

# ==========================================
# 3. t-SNE 실행 (차원 축소 512D -> 2D)
# ==========================================
print("⏳ Running t-SNE... (It may take a moment)")
tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
X_embedded = tsne.fit_transform(X_sample)

# 데이터프레임으로 정리
tsne_df = pd.DataFrame({
    'x': X_embedded[:, 0],
    'y': X_embedded[:, 1],
    'Sleep Stage': y_sample,
    'Subject': subj_sample
})

# ==========================================
# 4. 시각화 (Plotting)
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(20, 8))

# Plot 1: 수면 단계별 군집 (Sleep Stages)
sns.scatterplot(
    data=tsne_df, x='x', y='y', hue='Sleep Stage', 
    palette='viridis', s=60, alpha=0.7, ax=axes[0]
)
axes[0].set_title('t-SNE Visualization by Sleep Stage')
axes[0].grid(True, alpha=0.3)

# Plot 2: 피험자별 군집 (Subjects)
# 피험자가 너무 많으면 범례가 지저분하므로 상위 10명만 표시하거나 그냥 찍음
sns.scatterplot(
    data=tsne_df, x='x', y='y', hue='Subject', 
    palette='tab10', s=60, alpha=0.7, ax=axes[1]
)
axes[1].set_title('t-SNE Visualization by Subject (Individual Difference)')
axes[1].grid(True, alpha=0.3)

plt.show()


# In[24]:


import os
import glob
import json
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity

# 수면 단계 ID -> 텍스트 매핑
STAGE_MAP = {0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM", 5: "Unknown"}

class ChronosRetriever:
    def __init__(self, emb_dir="./embeddings", meta_path="/mnt/sting/ssum/SleepEDF_chronos2/metadata_labels.json"):
        self.emb_dir = emb_dir
        self.meta_path = meta_path

        self.user_data = {}     # { 'SC4001': (N_epochs, 512) }
        self.user_profiles = {} # { 'SC4001': (512,) } - User Mean Vector
        self.ids_map = {}       # { 'SC4001': ['ep0', 'ep1'...] }
        self.label_map = {}     # { 'SC4001E0_ep0': 0 (Wake) }

        self._load_metadata()  
        self._load_embeddings()

    def _load_metadata(self):
        """메타데이터 로드하여 라벨 매핑 생성"""
        print("🔄 Loading Metadata & Labels...")
        with open(self.meta_path, 'r') as f:
            meta_list = json.load(f)

        for item in meta_list:
            user_id = item['item_id'] # 예: SC4001E0
            labels = item['labels']

            # Epoch 단위로 라벨 매핑
            for i, label in enumerate(labels):
                key = f"{user_id}_ep{i}"
                self.label_map[key] = label

    def _load_embeddings(self):
        """임베딩 파일 로드 및 유저 프로파일 생성"""
        print("🔄 Loading Chronos Embeddings...")
        emb_files = sorted(glob.glob(os.path.join(self.emb_dir, "*_emb.npy")))
        id_files = sorted(glob.glob(os.path.join(self.emb_dir, "*_ids.npy")))

        for ef, idf in zip(emb_files, id_files):
            embs = np.load(ef)
            ids = np.load(idf)

            # ID: "SC4001E0_ep0" -> User: "SC4001"
            user_id = str(ids[0])[:6]

            if user_id not in self.user_data:
                self.user_data[user_id] = []
                self.ids_map[user_id] = []
            self.user_data[user_id].append(embs)
            self.ids_map[user_id].extend(ids)

        # Merge & Create User Profile (Aggregation)
        for uid in self.user_data:
            self.user_data[uid] = np.concatenate(self.user_data[uid], axis=0)
            self.user_profiles[uid] = np.mean(self.user_data[uid], axis=0)

        print(f"✅ Loaded profiles for {len(self.user_data)} users.")

    def retrieve(self, target_user_id, current_vector, top_k=3):
        """
        [2-Stage Retrieval]
        1. User Selection: 나랑 가장 체질(평균 뇌파)이 비슷한 유저 찾기
        2. Instance Selection: 그 유저 데이터 중 현재 내 파형과 가장 비슷한 에폭 찾기
        """
        # 1. User Selection (Profile Similarity)
        target_profile = self.user_profiles.get(target_user_id)

        # 만약 타겟 유저가 DB에 없으면(New User), 임시로 현재 벡터 사용
        if target_profile is None: 
            target_profile = current_vector

        best_user = None
        best_score = -1.0

        for uid, profile in self.user_profiles.items():
            if uid == target_user_id: continue # 자기 자신 제외

            # 코사인 유사도
            score = cosine_similarity(target_profile.reshape(1,-1), profile.reshape(1,-1))[0][0]
            if score > best_score:
                best_score = score
                best_user = uid

        if best_user is None:
            return [] # 유사한 유저를 못 찾음

        # 2. Instance Selection (Epoch Similarity)
        source_vectors = self.user_data[best_user]
        sim_scores = cosine_similarity(current_vector.reshape(1,-1), source_vectors)[0]

        # Top-K Indices
        top_indices = np.argsort(sim_scores)[::-1][:top_k]

        retrieved_examples = []
        for idx in top_indices:
            example_id = self.ids_map[best_user][idx]
            score = sim_scores[idx]

            # 라벨 가져오기
            label_int = self.label_map.get(example_id, 5) # 없으면 Unknown
            label_str = STAGE_MAP[label_int]

            retrieved_examples.append({
                "id": example_id,
                "score": score,
                "source_user": best_user,
                "label": label_str
            })

        return retrieved_examples, best_user, best_score

# Retriever 인스턴스 생성 (한 번만 실행)
retriever = ChronosRetriever()


# In[26]:


from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

# ==========================================
# LLM Connection Setup
# ==========================================
# Port: 11437 ~ 11444 중 하나 사용
LLM_URL = "http://rose.kaist.ac.kr:11437"
MODEL_NAME = "gpt-oss:20b"

print(f"🔌 Connecting to LLM ({MODEL_NAME}) at {LLM_URL}...")

try:
    llm = ChatOllama(
        base_url=LLM_URL,
        model=MODEL_NAME,
        temperature=0.1  # 분류 문제이므로 낮은 온도로 설정 (일관성)
    )
    print("✅ LLM Connection Ready!")
except Exception as e:
    print(f"❌ Connection Failed: {e}")
    llm = None


# In[27]:


def run_sleep_agent_simulation(target_user="SC4001", num_samples=5):
    """
    Sleep Agent 시뮬레이션
    :param target_user: 테스트할 유저 ID (앞 6자리)
    :param num_samples: 테스트할 에폭 수
    """
    print(f"🚀 Starting Simulation for User: {target_user}")

    # 해당 유저의 데이터 가져오기 (테스트용)
    if target_user not in retriever.user_data:
        print("❌ Target user data not found in embeddings.")
        return

    # 유저의 데이터 중 랜덤하게 몇 개 뽑아서 테스트
    total_epochs = len(retriever.user_data[target_user])
    test_indices = np.random.choice(total_epochs, num_samples, replace=False)

    results = []

    for idx in test_indices:
        # 1. Current Input (Test Sample)
        current_vec = retriever.user_data[target_user][idx]
        current_id = retriever.ids_map[target_user][idx]
        ground_truth_int = retriever.label_map.get(current_id, 5)
        ground_truth_str = STAGE_MAP[ground_truth_int]

        # 2. Retrieval (Chronos Engine)
        # 나랑 비슷한 유저를 찾고(User Selection), 그 안에서 비슷한 패턴(Instance)을 가져옴
        examples, best_source_user, user_sim_score = retriever.retrieve(target_user, current_vec, top_k=3)

        # 3. Prompt Construction
        # LLM에게 줄 문맥(Context) 생성
        context_text = ""
        for i, ex in enumerate(examples):
            context_text += f"{i+1}. [Source: {ex['source_user']}, Sim: {ex['score']:.2f}] -> Sleep Stage: {ex['label']}\n"

        prompt_content = f"""
You are an expert sleep stage classifier. 
I have retrieved historical sleep data from a user ({best_source_user}) who has a very similar brainwave profile to the current user (Similarity: {user_sim_score:.2f}).

Use these retrieved examples as a reference to predict the sleep stage of the current input.

[Retrieved Examples from Similar User]
{context_text}

[Current Input Info]
- This epoch belongs to User: {target_user}
- Chronos Embedding Vector is provided implicitly via retrieval.

Based on the examples above, what is the most likely sleep stage for the current input?
Answer with just the label (Wake, N1, N2, N3, REM).
"""

        # 4. LLM Inference
        if llm:
            try:
                response = llm.invoke([HumanMessage(content=prompt_content)])
                prediction = response.content.strip()
            except Exception as e:
                prediction = f"Error: {e}"
        else:
            prediction = "LLM_Not_Connected"

        # 5. Log Result
        print(f"\n[Test Epoch {idx}]")
        print(f" - True Label: {ground_truth_str}")
        print(f" - Source User: {best_source_user} (Profile Sim: {user_sim_score:.2f})")
        print(f" - Top-1 Example: {examples[0]['label']} (Score: {examples[0]['score']:.2f})")
        print(f" 🤖 LLM Prediction: {prediction}")

        results.append({
            "epoch_idx": idx,
            "true_label": ground_truth_str,
            "pred_label": prediction,
            "source_user": best_source_user,
            "top1_ex_label": examples[0]['label']
        })

    return pd.DataFrame(results)

# ==========================================
# 실행
# ==========================================
# SC4001 유저에 대해 5개 샘플 테스트
result_df = run_sleep_agent_simulation(target_user="SC4001", num_samples=5)

if result_df is not None:
    print("\n📊 Summary:")
    display(result_df)

