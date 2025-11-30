import pandas as pd
import numpy as np
import pulp
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from itertools import product
from dataclasses import dataclass
from typing import List, Dict

# ==========================================
# 0. Config (設定管理)
# ==========================================
@dataclass
class PushConfig:
    # カテゴリ数を簡単に変更可能
    TIME_SLOTS: List[str]
    CONTENTS: List[str]
    N_USERS: int = 1000
    N_SEGMENTS: int = 10  # 最適化時の粒度
    
    # 制約条件
    MAX_SEND_RATIO: float = 0.3  # 全体の30%までしか送らない
    MAX_OPTOUT_RATIO: float = 0.005 # 拒否率0.5%以下に抑える

# 設定インスタンス
config = PushConfig(
    TIME_SLOTS=["Morning", "Lunch", "Night"],
    CONTENTS=["Content_A", "Content_B", "Content_C"]
)

# ==========================================
# 1. Data Generation Module
# ==========================================
class DataGenerator:
    def __init__(self, cfg: PushConfig):
        self.cfg = cfg

    def generate_users(self):
        """ユーザー属性データを作成"""
        np.random.seed(42)
        users = pd.DataFrame({
            "user_id": range(self.cfg.N_USERS),
            "age": np.random.randint(20, 60, self.cfg.N_USERS),
            "gender": np.random.choice([0, 1], self.cfg.N_USERS), # 0:M, 1:F
            "activity_level": np.random.rand(self.cfg.N_USERS) # サービスの活発度
        })
        return users

    def generate_training_log(self, df_users):
        """ML学習用の過去ログ（正解ラベル付き）を作成"""
        # ユーザーごとにランダムな回数の過去配信履歴を作成
        logs = []
        for _, user in df_users.iterrows():
            n_samples = np.random.randint(5, 20) # 1人あたり5~20件の過去データ
            for _ in range(n_samples):
                t = np.random.choice(self.cfg.TIME_SLOTS)
                c = np.random.choice(self.cfg.CONTENTS)
                
                # --- 簡易的なGround Truth生成ロジック (MLに学習させるパターン) ---
                # 若者は夜に反応しやすい、女性はContent_Aが好き、等のダミー法則
                prob = 0.05 + (user["activity_level"] * 0.1)
                if t == "Night" and user["age"] < 30: prob += 0.1
                if c == "Content_A" and user["gender"] == 1: prob += 0.1
                if c == "Content_B" and t == "Lunch": prob += 0.05
                
                # 訪問したかどうか (Target)
                is_visit = 1 if np.random.rand() < prob else 0
                
                logs.append({
                    "user_id": user["user_id"],
                    "age": user["age"],
                    "gender": user["gender"],
                    "activity_level": user["activity_level"],
                    "time_slot": t,
                    "content": c,
                    "target_visit": is_visit
                })
        
        return pd.DataFrame(logs)

    def generate_candidates(self, df_users):
        """最適化対象となる「全ユーザー x 全時間 x 全コンテンツ」の候補データを作成"""
        candidates = []
        for _, user in df_users.iterrows():
            for t in self.cfg.TIME_SLOTS:
                for c in self.cfg.CONTENTS:
                    candidates.append({
                        "user_id": user["user_id"],
                        "age": user["age"],
                        "gender": user["gender"],
                        "activity_level": user["activity_level"],
                        "time_slot": t,
                        "content": c
                    })
        return pd.DataFrame(candidates)

# ==========================================
# 2. Machine Learning Module (CVR Prediction)
# ==========================================
class CVRModel:
    def __init__(self):
        # 簡易的なモデルとしてロジスティック回帰を使用 (実務ではLightGBM等)
        self.model = LogisticRegression(max_iter=1000)
        
    def _preprocess(self, df, is_train=True):
        """カテゴリ変数をOne-Hotエンコーディング"""
        df_proc = pd.get_dummies(df, columns=["time_slot", "content"], drop_first=False)
        # 訓練時と推論時でカラムを揃えるための処理が必要だが、今回は簡易化のため省略
        # 特徴量リストを返す
        features = [c for c in df_proc.columns if c not in ["user_id", "target_visit"]]
        return df_proc[features], features

    def train(self, df_train):
        X, self.features = self._preprocess(df_train)
        y = df_train["target_visit"]
        self.model.fit(X, y)
        print(f"[ML] Model trained. Accuracy: {self.model.score(X, y):.4f}")

    def predict(self, df_candidates):
        """候補データに対して訪問確率(r)を予測"""
        # 前処理（訓練時のカラム構成に合わせるダミー処理）
        df_proc = pd.get_dummies(df_candidates, columns=["time_slot", "content"], drop_first=False)
        # 訓練データにあって推論データにないカラムを0で埋める
        for f in self.features:
            if f not in df_proc.columns:
                df_proc[f] = 0
        
        probs = self.model.predict_proba(df_proc[self.features])[:, 1]
        return probs

# ==========================================
# 3. Segmentation Module
# ==========================================
class UserSegmenter:
    def __init__(self, n_segments=10):
        self.n_segments = n_segments
        self.kmeans = KMeans(n_clusters=n_segments, random_state=42)

    def create_segments(self, df_scored):
        """
        予測されたCVRに基づいてユーザーをセグメンテーションする
        入力: 全組み合わせのスコア付きデータ
        出力: セグメントIDが付与されたデータと、最適化用パラメータ
        """
        # Pivot: ユーザー x (Time_Content) のCVRベクトルを作成
        # 「似たようなタイミング・コンテンツに反応する人」をまとめる
        df_scored["feature_key"] = df_scored["time_slot"] + "_" + df_scored["content"]
        user_vectors = df_scored.pivot(index="user_id", columns="feature_key", values="pred_cvr")
        
        # K-Means実行
        clusters = self.kmeans.fit_predict(user_vectors)
        user_segment_map = pd.Series(clusters, index=user_vectors.index, name="segment_id")
        
        # 元データに結合
        df_scored = df_scored.merge(user_segment_map, on="user_id")
        
        # --- 最適化用にデータを集約 (Aggregation) ---
        # セグメント単位の人数 N_s
        seg_population = df_scored.groupby("segment_id")["user_id"].nunique().to_dict()
        
        # セグメント単位の平均CVR r_{s,t,a}
        # セグメント単位の平均拒否率 q_{s,t,a} (今回は簡易的にCVRの逆相関+ノイズで生成)
        df_agg = df_scored.groupby(["segment_id", "time_slot", "content"]).agg(
            avg_cvr=("pred_cvr", "mean")
        ).reset_index()
        
        # ダミーの拒否率生成 (CVRが高いとウザくない、低いとウザいという仮定)
        # q = 0.02 - (r * 0.05) 
        df_agg["avg_optout"] = (0.02 - df_agg["avg_cvr"] * 0.05).clip(0.001, 1.0)
        
        return df_scored, df_agg, seg_population

# ==========================================
# 4. Optimization Module
# ==========================================
class PushOptimizer:
    def __init__(self, cfg: PushConfig):
        self.cfg = cfg

    def solve(self, df_agg, segment_populations):
        """
        セグメント単位の線形計画問題を解く
        df_agg: segment_id, time_slot, content, avg_cvr, avg_optout
        """
        problem = pulp.LpProblem("Push_Optimization", pulp.LpMaximize)
        
        # 決定変数 x[s, t, a] (Continuous, 0~1)
        # 辞書キー用にタプル化
        keys = []
        data_map = {} # 計算高速化用
        
        for _, row in df_agg.iterrows():
            k = (row["segment_id"], row["time_slot"], row["content"])
            keys.append(k)
            data_map[k] = {
                "r": row["avg_cvr"],
                "q": row["avg_optout"],
                "N": segment_populations[row["segment_id"]]
            }
            
        x = pulp.LpVariable.dicts("x", keys, lowBound=0, upBound=1, cat="Continuous")
        
        # --- 目的関数 ---
        # Maximize sum(N_s * x_sta * r_sta)
        problem += pulp.lpSum([
            data_map[k]["N"] * x[k] * data_map[k]["r"] for k in keys
        ])
        
        # --- 制約条件 ---
        
        # 1. 全体配信数制約 (K)
        # sum(N_s * x_sta) <= TotalUsers * MaxRatio
        total_users = sum(segment_populations.values())
        K = total_users * len(self.cfg.TIME_SLOTS) * self.cfg.MAX_SEND_RATIO
        
        problem += pulp.lpSum([
            data_map[k]["N"] * x[k] for k in keys
        ]) <= K
        
        # 2. 全体拒否数制約 (L)
        # sum(N_s * x_sta * q_sta) <= TotalUsers * MaxOptoutRatio
        L = total_users * self.cfg.MAX_OPTOUT_RATIO
        
        problem += pulp.lpSum([
            data_map[k]["N"] * x[k] * data_map[k]["q"] for k in keys
        ]) <= L
        
        # 3. 排他制約
        # 各セグメント・各時間において、コンテンツの合計割合 <= 1
        # groupby相当の処理
        unique_segments = df_agg["segment_id"].unique()
        unique_times = df_agg["time_slot"].unique()
        
        for s in unique_segments:
            for t in unique_times:
                # このスロットに該当する変数だけ集める
                relevant_keys = [k for k in keys if k[0] == s and k[1] == t]
                if relevant_keys:
                    problem += pulp.lpSum([x[k] for k in relevant_keys]) <= 1.0

        # --- 実行 ---
        status = problem.solve(pulp.PULP_CBC_CMD(msg=0))
        print(f"[Opt] Status: {pulp.LpStatus[status]}")
        print(f"[Opt] Objective (Expected Visits): {pulp.value(problem.objective):.2f}")
        
        # 結果の付与
        df_agg["opt_ratio"] = [x[(row["segment_id"], row["time_slot"], row["content"])].value() for _, row in df_agg.iterrows()]
        return df_agg

# ==========================================
# Main Pipeline
# ==========================================
def main():
    # 1. データ生成
    print("--- 1. Data Generation ---")
    gen = DataGenerator(config)
    df_users = gen.generate_users()
    df_train_log = gen.generate_training_log(df_users)
    print(f"Users: {len(df_users)}, Logs: {len(df_train_log)}")

    # 2. MLモデル学習と予測
    print("\n--- 2. Machine Learning ---")
    model = CVRModel()
    model.train(df_train_log)
    
    # 全候補（User x Time x Content）の作成と予測
    df_candidates = gen.generate_candidates(df_users)
    df_candidates["pred_cvr"] = model.predict(df_candidates)
    print("Prediction complete.")

    # 3. セグメンテーション
    print("\n--- 3. Segmentation ---")
    # CVRの傾向（ベクトル）に基づいてユーザーをまとめる
    segmenter = UserSegmenter(n_segments=config.N_SEGMENTS)
    df_scored, df_agg_params, seg_pops = segmenter.create_segments(df_candidates)
    print(f"Segmented into {config.N_SEGMENTS} groups.")
    print(df_agg_params.head())

    # 4. 最適化実行
    print("\n--- 4. Optimization ---")
    optimizer = PushOptimizer(config)
    df_result = optimizer.solve(df_agg_params, seg_pops)
    
    # 5. 結果確認
    print("\n--- Final Plan (Sample) ---")
    # 配信割合が0より大きいものを表示
    active_plan = df_result[df_result["opt_ratio"] > 0.001].copy()
    active_plan["expected_sends"] = active_plan.apply(lambda r: seg_pops[r["segment_id"]] * r["opt_ratio"], axis=1)
    
    print(active_plan.sort_values(["segment_id", "time_slot"]).head(10))
    
    print("\nTotal Expected Sends:", active_plan["expected_sends"].sum())

if __name__ == "__main__":
    main()