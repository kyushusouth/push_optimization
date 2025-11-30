# Push 最適化

## 背景

アプリをインストールしたユーザーに対し、Push 通知を送ることが可能である。Push 通知には、例えば以下のようなチューニングのしどころがあると考える。

- どのユーザーに送るべきか
- 通知の内容はなにが良いか
- いつ送るべきか
- どれくらいの頻度で送るべきか

## 目的

Push 通知の最適化をダミーデータを通した実験によって学ぶこと。

## 実験 1

### 背景・目的

### 検討ロジック

次のように定式化した。

```math
\begin{align*}
    \text{Maximize} \quad & \sum_{s \in S} \sum_{t \in T} \sum_{a \in A} N_{s}x_{s, t, a}r_{s, t, a} \\
    \text{s.t.} \quad & \sum_{s \in S} \sum_{t \in T} \sum_{a \in A} N_{s}x_{s, t, a} \le K \\
    & \sum_{a \in A} x_{s, t, a} \le 1, \quad \forall s \in S, t \in T \\
    & \sum_{s \in S} \sum_{t \in T} \sum_{a \in A} N_{s}x_{s, t, a}q_{s, t, a} \le L \\
    & x_{s, t, a} \in [0, 1], \quad \forall s \in S, t \in T, a \in A \\
    & x_{s, t, a} \ge 0.1, \quad \forall s \in S, t \in T, a \in A \\
\end{align*}
```

記号の定義は次の通りである。

- $S$: ユーザーセグメント集合。
- $T$: 時間セグメント集合。
- $A$: Push 通知コンテンツ集合。
- $N_{s}$: ユーザーセグメント$s$に属するユーザー数
- $x_{s, t, a}$: ユーザーセグメント$s$に対する時間セグメント$t$での Push 通知$a$の送信割合。
- $r_{s, t, a}$: ユーザーセグメント$s$に時間セグメント$t$で Push 通知$a$を送信した際のサービス訪問率。
- $q_{s, t, a}$: ユーザーセグメント$s$に時間セグメント$t$で Push 通知$a$を送った時に Push 通知を拒否する設定に変更する確率。
- $K$: ある期間で送ることができる Push 通知の総数。
- $L$: 期待 Push 拒否ユーザー数の上限。

### 実験方法

機械学習モニタリング
最適化の結果

### 結果

## 参考文献

- [Notification Volume Control and Optimization System at Pinterest](http://cdn-static.findly.com.s3.amazonaws.com/wp-content/uploads/sites/1641/2021/08/12173522/notifications-kdd18.pdf#page=2.07)
- [Should I send this notification? Optimizing push notifications decision making by modeling the future.](https://arxiv.org/pdf/2202.08812#page=5.08)
- [Real-World Product Deployment of Adaptive Push Notification Scheduling on Smartphones](https://www.researchgate.net/profile/Tadashi-Okoshi/publication/334712474_Real-World_Product_Deployment_of_Adaptive_Push_Notification_Scheduling_on_Smartphones/links/5d4a0d1aa6fdcc370a80ddee/Real-World-Product-Deployment-of-Adaptive-Push-Notification-Scheduling-on-Smartphones.pdf)
