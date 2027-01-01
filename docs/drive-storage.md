# Colab 実験成果物の Google Drive 保存

Colab のランタイムが切断または再起動すると、ランタイム側の `/content` に置いた実験成果物は失われる。
スクリプト、設定、実験計画、レポートはこのプロジェクトの Git を正本とする。
再起動をまたいで保持する必要がある Git 管理対象外のデータは My Drive の `/MyDrive/discrete-landscape-research` に保存する。
Colab で `/content/drive` に Google Drive をマウントしたときのパスは `/content/drive/MyDrive/discrete-landscape-research` となる。

## ディレクトリ構成

```text
MyDrive/discrete-landscape-research/
├── data/                              # 必要なデータセットがある場合のみ作成
│   └── <data-id>/<version>/
└── runs/
    ├── E000/
    │   └── <run-id>/
    │       ├── metadata.json          # 実行環境、状態、Git と設定の参照
    │       ├── metrics.jsonl          # 学習と評価の時系列
    │       ├── observations.npz       # 観測インデックスと確認用の三値格子
    │       ├── summary.json           # 結果、評価回数、量子化スケール
    │       └── checkpoints/
    │           └── step-<step>.pt      # 初期、中間、学習後の重み
    └── E101/
        └── <run-id>/
            ├── metadata.json
            ├── metrics.jsonl
            ├── observations/          # 途中保存する場合の観測チャンク
            ├── observations.npz       # 集約した座標、状態、Loss、観測マスク
            └── summary.json
```

実験 ID と run-id を保存単位にする。
E101 のディレクトリは実行時に作成する。
保存が必要な実行ログや追加のチェックポイントは生成した run に置く。
既存の E000 の `source-provenance.json` は、実行時のソースの由来だけを記録している。
Drive の実行メタデータには、Git コミット、設定のリポジトリ内パスと検証用ハッシュ、実行オプションなど、実行条件をたどるための情報を記録する。
Git 管理のレポートに Drive 上のパスと参照する run-id を記載する。
複数 run を ZIP で保存する場合は、`runs/<実験ID>/` に配置し、ZIP 内に run-id ごとのディレクトリを保持する。
保存後に Drive 上の ZIP を読み戻して SHA-256 を照合し、保存先とハッシュを実験レポートに記載する。

## 実験計画に沿った保存対象

| 実験 | 保存するデータ |
|---|---|
| E000 | 初期、中間、学習後のチェックポイント、観測集合のインデックス、Loss の再現確認に必要な指標 |
| E101〜E105 | 断面の基準チェックポイントの参照元、対象パラメータ、座標軸とコード、量子化スケール、データ ID、評価条件、算出した Loss と完了済み座標 |
| E200〜E399 | 元の全格子を指す run-id、公開する観測点のマスク、評価予算と履歴、結果。未公開の Loss は評価側に保持し、推定器や探索器には公開点だけを渡す |
| E400〜E599 | 部分空間や集団の定義、学習と評価の履歴、離散状態、必要なチェックポイントと再開状態 |

D1 のように Git 上の設定と seed から再生成できるデータは、必要な観測集合のインデックスを run に保存する。
再生成できない入力が必要な場合は、`data/<data-id>/<version>/` を作り、由来、分割と検証用ハッシュを記録する。
認証情報は成果物に含めない。

## 実行と再起動後の確認

Colab で Drive をマウントする。

```python
from google.colab import drive

drive.mount("/content/drive")
```

保存が必要な場合は、Git から取得した E000 を Colab の作業ディレクトリに配置し、Drive の `runs` を出力先に指定する。
`--no-config-copy` を指定すると、設定ファイルのパスとハッシュが実行メタデータに記録される。
初期、中間、学習後のチェックポイントは、ランナーが各時点でこの保存先へ書き込む。

```bash
python experiments/E000/run.py --device cpu --no-config-copy \
  --output-root /content/drive/MyDrive/discrete-landscape-research/runs
```

長い格子観測では、完了済み座標を含むチャンクが閉じた時点で Drive に保存する。
途中終了した run を再開できる実装では、同じ設定と基準チェックポイントを確認し、読み取れた完了済み座標を飛ばす。
観測チャンクからの再開は E101 以降で実装する。
現行の E000 チェックポイントはモデルの読込用なので、学習を再実行する場合は新しい run-id を使う。
切断後は Drive を再マウントし、`metadata.json` の実行状態と必要ファイルを確認する。
終了処理より前に切断された run では、実行状態に `running` が残る場合がある。

## Phase 12 の自然言語データとチェックポイント

日本語Wikipediaの固定版、Tokenizer、パッキング済み系列を共通データとして保存する。
データのディレクトリ名には出典、版、語彙数と文脈長を含める。
`manifest.json` に由来、分割、系列数、有効予測トークン数、各ファイルのSHA-256を記録する。
学習時にはtrainとvalidationをColabのローカル領域にコピーし、ハッシュを照合する。
testは条件固定後の評価で読み込む。

```text
MyDrive/discrete-landscape-research/
├── data/
│   └── ja-wikipedia-20231101-sp8192-c512-v1/
│       ├── manifest.json
│       ├── sources.jsonl
│       ├── tokenizer.model
│       ├── tokenizer.vocab
│       ├── train.bin
│       ├── validation.bin
│       └── test.bin
└── runs/
    └── E548/
        ├── operations/                # データ準備、回帰、各比較の実行ログ
        └── <run-id>/
            ├── config.json           # Gitコミットと実行条件の記録
            ├── progress.json         # 検証曲線と最新checkpointへの参照
            ├── diagnostics.json
            ├── checkpoint-<step>.pt
            ├── done.json             # 完走時の指標、容量、最終checkpoint
            └── heldout-test.json      # 条件固定後に個別に生成
```

実行するコードと学習設定はGitで管理する。
再起動後は同じブランチを取得し、同じGPUと設定でsweepを再実行する。
完了済みの条件を除外し、中断した条件は最後に保存されたcheckpointから新しいrun-idで再開する。
checkpointには重み、カウンタまたはOptimizer、乱数、更新数、有効提示トークン数、データの位置を保持する。

## Phase 13 の保存先

自然言語のE551、E552、E554では、E548のデータとTokenizerを共用する。
学習のログ、チェックポイントは `runs/E551`、`runs/E552`、`runs/E554` に実験別に保存する。
E554の継続実行の `config.json` には、引き継いだE552のチェックポイントの参照先を記録する。
E554の補助評価は独立したrun-idに保存し、E548でも参照したtestにはその旨を記録する。

CPUで人工課題を測るE553では、run-idごとに `config.json`、`metadata.json`、`summary.json`、`observations.json`、`checkpoint.pt` を保存する。
D2は低頻度・高頻度遷移の指標を `frequency-slices.json` に記録する。

## Phase 14 の保存先

自然言語のE557、E558、E559では、E548のデータとTokenizerを共用する。
CPUの人工課題は `runs/E556` と `runs/E557` に、学習曲線とチェックポイントをrun-idごとに保存する。
E556の実行条件には再開元E553のrunを記録し、検証曲線には共通介入ペアのハッシュを含める。
E557の追加勾配診断は `runs/E557/<run-id>/result.json` に保存する。
E558の後処理診断は `runs/E558/<run-id>/metadata.json`、条件別JSONと `done.json` に記録する。
E559は `runs/E559` に分岐先を保存し、`config.json` にE552の再開元と強度スケジュールを記録する。

## Phase 15 の保存先

E562以降の自然言語実験も、E548のデータとTokenizerを共用する。
E562の学習は `runs/E562/<run-id>/` に保存し、実行条件、環境、学習曲線、テンソル別診断とチェックポイントを記録する。
チェックポイントには行列の更新幅、信号尺度、格子尺度を保存する。
中断から再開するときは同じ設定を指定し、既存のチェックポイントを読み込んで新しいrun-idを発行する。
コード頻度分布を含む比較の集計とColab実行ログは `runs/E562/session-logs/` に保存する。
E563では同じ8Mチェックポイントからの分岐を `runs/E563/<run-id>/` に保存する。
幅を切り替えた条件では、切替前後の評価と変位を `matrix-width-switch.json` に記録し、切替直後のチェックポイントも別名で保存する。
E564の自然言語と人工課題は `runs/E564/<run-id>/` に保存する。
固定チェックポイントの補助評価は同じディレクトリ配下の `<日時>-confirmation-<識別子>/` に保存し、参照したチェックポイントと既参照testの使用有無を記録する。

## Phase 16 の保存先

E566は `runs/E566/<run-id>/` に人工課題の曲線、ステップ別観測、チェックポイント、幅切替前後のNLLを保存する。
自然言語は既存のE548のデータとTokenizerを共用する。
E567は `runs/E567/<run-id>/` に学習曲線、テンソル別診断、行列履歴を含むチェックポイントを保存する。
E568の判定は `runs/E568/session-logs/` に保存する。
E569は通常設定と決定論的設定の試行を別runとして `runs/E569/<run-id>/` に残す。
幅切替直後のチェックポイント、32更新からの再開元、連続更新との照合結果を記録する。

## Phase 17 の保存先

E570の設定、検証曲線、テンソル別診断とチェックポイントは `runs/E570/<run-id>/` に置く。
A2/A3のチェックポイントには診断専用の連続マスターを含める。
E572の97.6M学習は `runs/E572/<run-id>/` に保存する。
継続先には8Mの再開元、P15の幅切替前後の評価、切替直後のチェックポイントを記録する。
E574の計測用runは `runs/E574/<run-id>/` に置く。
内訳は `memory-profile.json` に記録し、通常runnerの対照、逐次処理の再開元と照合結果は `runs/E574/session-logs/` に集計する。

## Phase 18 の保存先

E575〜E579のチェックポイント、学習位置、環境、累積行列演算量と評価値は `runs/<実験ID>/<run-id>/` に保存する。
診断の内訳、参照runとの比較、条件付き実験の判定は同じ実験IDの `session-logs/` を参照する。
E575はE572の8M対照とE548の固定データを再利用する。

## Phase 19 の保存先

E580〜E584の設定、実測曲線、累積行列演算量とチェックポイントは `runs/<実験ID>/<run-id>/` に保存する。
`session-logs/` には、信号と遷移の比較、E582の固定信号較正、E583の長期進行判定、E584の累積保持の照合を置く。
E583の幅切替直後の状態は、同じstepの切替前状態と照合できる別名のチェックポイントに保存する。
E584で内訳を計測したrunは `memory-profile.json` にストレージと勾配サンプルを保存する。
