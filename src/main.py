import datetime
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pulp
import seaborn as sns
import shap
import yaml
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from tqdm import tqdm

sns.set_style("whitegrid")


class Config(BaseModel):
    """設定管理クラス

    Attributes:
        seed (int): シード値
        time_slots (list[str]): 時間セグメントリスト
        contents (list[str]): 通知コンテンツリスト
        n_users (int): 総ユーザー数
        n_samples_per_user (int): ユーザーごとの生成サンプル数
        n_user_segments (int): 最適化におけるユーザーセグメント数
        max_optout_ratio (float): 期待通知拒否ユーザー割合
        num_cols (list[str]): 量的変数名リスト
        cat_cols (list[str]): 質的変数名リスト
    """

    seed: int
    time_slots: list[str]
    contents: list[str]
    n_users: int
    n_samples_per_user: int
    n_user_segments: int
    max_optout_ratio: float
    num_cols: list[str]
    cat_cols: list[str]

    @classmethod
    def load(cls, config_path: Path) -> "Config":
        """パラメータの値をファイルから読み込んでインスタンスを作成

        Args:
            config_path (Path): パラメータの値が書かれたYAMLファイルまでのパス

        Returns:
            Config: Configインスタンス
        """
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        return cls(**cfg)


class DataGenerator:
    def __init__(self, cfg: Config, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng

    def generate_users(self) -> pd.DataFrame:
        """ユーザー属性データを生成

        Returns:
            pd.DataFrame: ユーザー属性データ
        """
        df_users = pd.DataFrame(
            {
                "user_id": np.arange(self.cfg.n_users),
                "age": self.rng.integers(18, 100, self.cfg.n_users),
                "gender": self.rng.integers(0, 2, self.cfg.n_users),
                "activity_level": self.rng.random(self.cfg.n_users),
            }
        )
        return df_users

    def generate_logs(self, df_users: pd.DataFrame) -> pd.DataFrame:
        """ログデータを生成

        Args:
            df_users (pd.DataFrame): ユーザー属性データ

        Returns:
            pd.DataFrame: ダミーログデータ
        """
        logs = []
        optout_users = set()
        for row in tqdm(
            df_users.itertuples(), desc="generating dummy data", total=len(df_users)
        ):
            n_samples = self.rng.integers(1, 5)
            for _ in range(n_samples):
                if row.user_id in optout_users:
                    continue

                t = self.rng.choice(self.cfg.time_slots)
                c = self.rng.choice(self.cfg.contents)

                visit_rate = 0.05 + row.activity_level * 0.1
                if t == "Night" and row.age < 30:
                    visit_rate += 0.1
                if c == "A" and row.gender == 1:
                    visit_rate += 0.1
                if c == "B" and t == "Evening":
                    visit_rate += 0.05
                visit_flg = 1 if self.rng.random() < visit_rate else 0

                optout_rate = self.rng.normal(0.001, 0.001)
                optout_flg = 1 if self.rng.random() < optout_rate else 0
                if optout_flg:
                    optout_users.add(row.user_id)

                logs.append(
                    {
                        "user_id": row.user_id,
                        "age": row.age,
                        "gender": row.gender,
                        "activity_level": row.activity_level,
                        "time_slot": t,
                        "content": c,
                        "visit_flg": visit_flg,
                        "optout_flg": optout_flg,
                    }
                )
        return pd.DataFrame(logs)

    def generate_candidates(self, df_users: pd.DataFrame) -> pd.DataFrame:
        """ユーザー * 時間 * コンテンツの組み合わせを網羅したデータを生成

        Args:
            df_users (pd.DataFrame): ユーザーデータ

        Returns:
            pd.DataFrame: 生成データ
        """
        candidates = []
        for row in tqdm(
            df_users.itertuples(), desc="generating candidates", total=len(df_users)
        ):
            for t in self.cfg.time_slots:
                for c in self.cfg.contents:
                    candidates.append(
                        {
                            "user_id": row.user_id,
                            "age": row.age,
                            "gender": row.gender,
                            "activity_level": row.activity_level,
                            "time_slot": t,
                            "content": c,
                        }
                    )
        return pd.DataFrame(candidates)


class MLModule:
    def __init__(self, cfg: Config, target_col: str, result_dir: Path) -> None:
        self.cfg = cfg
        self.target_col = target_col
        self.result_dir = result_dir

        self.model = lgb.LGBMClassifier(
            objective="binary",
            num_iterations=1000,
            learning_rate=0.01,
            num_leaves=31,
            min_data_in_leaf=20,
            random_state=cfg.seed,
            importance_type="gain",
        )
        self.encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=np.nan
        )

    def _preprocess(self, x):
        if not hasattr(self.encoder, "categories_"):
            self.encoder.fit(x)
        return self.encoder.transform(x)

    def train(self, df_train: pd.DataFrame, df_val: pd.DataFrame) -> "MLModule":
        """モデルの学習

        Args:
            df_train (pd.DataFrame): 学習データ
            df_val (pd.DataFrame): 検証データ

        Returns:
            MLModule: 学習済みモデル
        """
        df_train[self.cfg.cat_cols] = self._preprocess(df_train[self.cfg.cat_cols])
        df_val[self.cfg.cat_cols] = self._preprocess(df_val[self.cfg.cat_cols])
        self.model.fit(
            X=df_train[self.cfg.num_cols + self.cfg.cat_cols],
            y=df_train[self.target_col],
            eval_set=[
                (
                    df_val[self.cfg.num_cols + self.cfg.cat_cols],
                    df_val[self.target_col],
                )
            ],
            eval_metric=["binary_logloss"],
            categorical_feature=self.cfg.cat_cols,
            callbacks=[
                lgb.early_stopping(stopping_rounds=100),
                lgb.log_evaluation(period=1),
            ],
        )

        _, ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 8), dpi=300)
        lgb.plot_metric(self.model, "binary_logloss", ax=ax)
        plt.tight_layout()
        plt.savefig(self.result_dir.joinpath(f"{self.target_col}_lr_curve.png"))
        plt.close()

        _, ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 8), dpi=300)
        lgb.plot_importance(self.model, ax=ax)
        plt.tight_layout()
        plt.savefig(
            self.result_dir.joinpath(f"{self.target_col}_feature_importance.png")
        )
        plt.close()

        explainer = shap.TreeExplainer(self.model)
        shap_samples = df_val[self.cfg.num_cols + self.cfg.cat_cols].sample(1000)
        shap_values = explainer.shap_values(shap_samples)

        _, ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 8), dpi=300)
        shap.summary_plot(shap_values, shap_samples, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(self.result_dir.joinpath(f"{self.target_col}_shap_bar.png"))
        plt.close()

        _, ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 8), dpi=300)
        shap.summary_plot(shap_values, shap_samples, plot_type="dot", show=False)
        plt.tight_layout()
        plt.savefig(self.result_dir.joinpath(f"{self.target_col}_shap_dot.png"))
        plt.close()
        return self.model

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """モデルによる予測

        Args:
            df (pd.DataFrame): 予測データ

        Returns:
            np.ndarray: 予測確率
        """
        df[self.cfg.cat_cols] = self._preprocess(df[self.cfg.cat_cols])
        pred_proba = self.model.predict_proba(
            df[self.cfg.num_cols + self.cfg.cat_cols]
        )[:, 1]
        return pred_proba


def user_segmentation(cfg: Config, df_cand: pd.DataFrame) -> pd.DataFrame:
    """ユーザーをセグメントで分割する

    Args:
        cfg (Config): Configインスタンス
        df_cand (pd.DataFrame): 候補データ

    Returns:
        pd.DataFrame: ユーザーセグメントを持ったデータ
    """
    df_segment = (
        df_cand.groupby("user_id")
        .agg(
            n_users=("user_id", "nunique"),
            mean_pred_visit_rate=("pred_visit_rate", "mean"),
            mean_pred_optout_rate=("pred_optout_rate", "mean"),
        )
        .reset_index()
    )
    df_segment = df_segment.assign(
        pred_visit_rate_label=pd.qcut(
            df_segment["mean_pred_visit_rate"], cfg.n_user_segments, duplicates="drop"
        ),
        pred_optout_rate_label=pd.qcut(
            df_segment["mean_pred_optout_rate"], cfg.n_user_segments, duplicates="drop"
        ),
    )
    df_segment["user_segment"] = (
        df_segment["pred_visit_rate_label"].astype(str)
        + "_"
        + df_segment["pred_optout_rate_label"].astype(str)
    )
    return df_segment


def solve_assignment_optimization_problem(
    n_users: int,
    user_segments: list[str],
    time_slots: list[str],
    contents: list[str],
    n_users_map: dict[str, int],
    visit_rate_map: dict[tuple[str, str, str], float],
    optout_rate_map: dict[tuple[str, str, str], float],
    send_limit: int,
    allowed_optout_ratio: float,
    min_assign_ratio: float,
) -> pulp.LpVariable | None:
    """Pushの通知の割り当て最適化問題を解く

    Args:
        n_users (int): 総ユーザー数
        user_segments (list[str]): ユーザーセグメントリスト
        time_slots (list[str]): 時間セグメントリスト
        contents (list[str]): 通知コンテンツリスト
        n_users_map (dict[str, int]): ユーザーセグメントをキー、ユーザー数をバリューとする辞書
        visit_rate_map (dict[tuple[str, str, str], float]): ユーザーセグメント、時間セグメント、通知コンテンツをキー、訪問率をバリューとする辞書
        optout_rate_map (dict[tuple[str, str, str], float]): ユーザーセグメント、時間セグメント、通知コンテンツをキー、通知拒否率をバリューとする辞書
        send_limit (int): 送信上限数
        allowed_optout_ratio (float): 許容されるPush通知拒否ユーザー割合
        min_assign_ratio (float): セグメントごとの最小送信割合

    Returns:
        pulp.LpVariable: 最適解。解けなかった場合はNoneを返す。
    """

    prob = pulp.LpProblem("push_assignment_optimization", pulp.LpMaximize)

    x = pulp.LpVariable.dicts(
        "x",
        (user_segments, time_slots, contents),
        lowBound=0,
        upBound=1,
        cat=pulp.LpContinuous,
    )

    prob += pulp.lpSum(
        [
            x[s][t][a] * n_users_map[s] * visit_rate_map[(s, t, a)]
            for s in user_segments
            for t in time_slots
            for a in contents
        ]
    )

    prob += (
        pulp.lpSum(
            [
                x[s][t][a] * n_users_map[s]
                for s in user_segments
                for t in time_slots
                for a in contents
            ]
        )
        <= send_limit
    )

    for s in user_segments:
        for t in time_slots:
            prob += pulp.lpSum([x[s][t][a] for a in contents]) <= 1

    prob += (
        pulp.lpSum(
            [
                x[s][t][a] * n_users_map[s] * optout_rate_map[(s, t, a)]
                for s in user_segments
                for t in time_slots
                for a in contents
            ]
        )
        <= allowed_optout_ratio * n_users
    )

    for s in user_segments:
        for t in time_slots:
            for a in contents:
                prob += x[s][t][a] >= min_assign_ratio

    prob.solve()

    if pulp.LpStatus[prob.status] != "Optimal":
        return None

    return x


def assign_push_content(
    user_segments: list[str],
    time_slots: list[str],
    contents: list[str],
    solution: pulp.LpVariable,
    df_test: pd.DataFrame,
    df_segment: pd.DataFrame,
    rng: np.random.Generator,
):
    """Pushの割り当てを行う

    Args:
        user_segments (list[str]): ユーザーセグメントリスト
        time_slots (list[str]): 時間セグメントリスト
        contents (list[str]): コンテンツリスト
        solution (pulp.LpVariable): 最適化問題を解いて得られた割り当て割合
        df_test (pd.DataFrame): テストデータ
        df_segment (pd.DataFrame): ユーザーセグメントデータ
        rng (np.random.Generator): 乱数ジェネレータ

    Returns:
        pd.DataFrame: 割り当て結果
    """
    assign_rates = []
    assign_rate_map = {}
    for s in user_segments:
        assign_rate_map[s] = {}
        for t in time_slots:
            assign_rate_map[s][t] = {}
            for a in contents:
                assign_rates.append(
                    {
                        "user_segment": s,
                        "time_slot": t,
                        "content": a,
                        "assign_rate": solution[s][t][a].value(),
                    }
                )
                assign_rate_map[s][t][a] = solution[s][t][a].value()

    df_assign = pd.DataFrame(assign_rates)
    df_assign = df_assign.pivot(
        index=["user_segment", "time_slot"],
        columns="content",
        values="assign_rate",
    ).reset_index()

    df_test_assign = df_test.copy()
    df_test_assign = df_test_assign.merge(
        df_segment[["user_id", "user_segment"]], on="user_id", how="left"
    )
    assign_contents = []
    for row in tqdm(
        df_test_assign.itertuples(),
        desc="assigning contents",
        total=len(df_test_assign),
    ):
        s = row.user_segment
        t = row.time_slot
        assign_row = df_assign.loc[
            (df_assign["user_segment"] == s) & (df_assign["time_slot"] == t)
        ]
        ars = []
        for a in contents:
            ars.append(assign_row[a].to_numpy().item())
        ars.append(1 - sum(ars))
    df_test_assign["assigned_content"] = assign_contents
    return df_test_assign


def calc_metrics(
    df_test: pd.DataFrame,
    test_users: list[int],
    df_test_assign: pd.DataFrame,
) -> tuple[float, float, float, float, float, float, float, float]:
    """評価指標の計算

    Args:
        df_test (pd.DataFrame): テストデータ
        test_users (list[int]): テストユーザー
        df_test_assign (pd.DataFrame): Pushの割り当てを行ったデータ

    Returns:
        tuple[float, float, float, float, float, float, float, float]: 評価指標一覧
    """
    df_test_agg = (
        df_test.groupby("user_id")
        .agg(visit_flg=("visit_flg", "max"), optout_flg=("optout_flg", "max"))
        .reset_index()
    )
    visit_rate = df_test_agg["visit_flg"].mean()
    optout_rate = df_test_agg["optout_flg"].mean()
    n_visit_users = len(test_users) * visit_rate
    n_optout_users = len(test_users) * optout_rate

    df_test_assign_agg = (
        df_test_assign.loc[
            df_test_assign["content"] == df_test_assign["assigned_content"]
        ]
        .groupby("user_id")
        .agg(visit_flg=("visit_flg", "max"), optout_flg=("optout_flg", "max"))
        .reset_index()
        .agg(
            visit_rate=("visit_flg", "mean"),
            optout_rate=("optout_flg", "mean"),
        )
    )
    visit_rate_assign = df_test_assign_agg["visit_flg"].mean()
    optout_rate_assign = df_test_assign_agg["optout_flg"].mean()
    n_visit_users_assign = len(test_users) * visit_rate_assign
    n_optout_users_assign = len(test_users) * optout_rate_assign
    return (
        visit_rate,
        optout_rate,
        n_visit_users,
        n_optout_users,
        visit_rate_assign,
        optout_rate_assign,
        n_visit_users_assign,
        n_optout_users_assign,
    )


def main():
    root_dir = Path("~/dev/push_optimization").expanduser()

    result_dir = root_dir.joinpath(
        "result",
        datetime.datetime.now(
            tz=datetime.timezone(datetime.timedelta(hours=9))
        ).strftime("%Y%m%d_%H%M%S"),
    )
    result_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config.load(root_dir.joinpath("src", "config.yml"))
    rng = np.random.default_rng(cfg.seed)
    send_limit = 1000000
    min_assign_ratio = 0.05

    data_gen = DataGenerator(cfg, rng)
    visit_model = MLModule(cfg, "visit_flg", result_dir)
    optout_model = MLModule(cfg, "optout_flg", result_dir)

    df_users = data_gen.generate_users()
    df_logs = data_gen.generate_logs(df_users)

    users = df_users["user_id"].unique().tolist()
    train_val_users, test_users = train_test_split(
        users, test_size=0.2, random_state=cfg.seed
    )
    train_users, val_users = train_test_split(
        train_val_users, test_size=0.2, random_state=cfg.seed
    )

    df_train = df_logs.loc[df_logs["user_id"].isin(train_users)].copy()
    df_val = df_logs.loc[df_logs["user_id"].isin(val_users)].copy()
    df_test = df_logs.loc[df_logs["user_id"].isin(test_users)].copy()

    visit_model.train(df_train, df_val)
    optout_model.train(df_train, df_val)

    df_cand = data_gen.generate_candidates(
        df_users.loc[df_users["user_id"].isin(test_users)]
    )
    df_cand["pred_visit_rate"] = visit_model.predict(df_cand.copy())
    df_cand["pred_optout_rate"] = optout_model.predict(df_cand.copy())

    df_segment = user_segmentation(cfg, df_cand)
    df_cand = df_cand.merge(
        df_segment[["user_id", "user_segment"]], on="user_id", how="left"
    )

    n_users = df_cand["user_id"].nunique()
    user_segments = df_cand["user_segment"].unique().tolist()
    time_slots = df_cand["time_slot"].unique().tolist()
    contents = df_cand["content"].unique().tolist()
    n_users_map = df_cand.groupby("user_segment")["user_id"].nunique().to_dict()
    visit_rate_map = (
        df_cand.groupby(["user_segment", "time_slot", "content"])["pred_visit_rate"]
        .mean()
        .to_dict()
    )
    optout_rate_map = (
        df_cand.groupby(["user_segment", "time_slot", "content"])["pred_optout_rate"]
        .mean()
        .to_dict()
    )

    results = []
    for allowed_optout_ratio in [0.001, 0.003, 0.005, 0.01]:
        solution = solve_assignment_optimization_problem(
            n_users,
            user_segments,
            time_slots,
            contents,
            n_users_map,
            visit_rate_map,
            optout_rate_map,
            send_limit,
            allowed_optout_ratio,
            min_assign_ratio,
        )

        df_test_assign = assign_push_content(
            user_segments, time_slots, contents, solution, df_test, df_segment, rng
        )

        (
            visit_rate,
            optout_rate,
            n_visit_users,
            n_optout_users,
            visit_rate_assign,
            optout_rate_assign,
            n_visit_users_assign,
            n_optout_users_assign,
        ) = calc_metrics(df_test, test_users, df_test_assign)

        results.append(
            {
                "visit_rate": visit_rate,
                "optout_rate": optout_rate,
                "n_visit_users": n_visit_users,
                "n_optout_users": n_optout_users,
                "visit_rate_assign": visit_rate_assign,
                "optout_rate_assign": optout_rate_assign,
                "n_visit_users_assign": n_visit_users_assign,
                "n_optout_users_assign": n_optout_users_assign,
            }
        )

    df_result = pd.DataFrame(results)
    df_result.to_csv(result_dir.joinpath("result.csv"))


if __name__ == "__main__":
    main()
