# リポジトリ構成・実験管理

## 1. ディレクトリ構成

以下は今後作成する構成。初期ドキュメント配布物に未実装のコードや空ディレクトリを含める必要はない。

```text
discrete-landscape-research/
├── AGENTS.md             # Codex向け作業規則
├── README.md             # 目的・セットアップ・実行方法
├── pyproject.toml        # 依存関係・パッケージ設定
├── .gitignore
├── docs/
│   ├── concept.md
│   ├── hypotheses-and-methods.md
│   ├── experiment-plan.md
│   ├── repository-layout.md
│   ├── experiment-index.md    # 実験一覧・状態・主要結果
│   ├── decisions.md           # 方針変更・採用・棄却の記録
│   └── templates/
│       └── experiment-report.md
├── src/
│   └── landscape/
│       ├── models/        # 固定Transformer、補助テストモデル
│       ├── data/          # 人工言語生成・分割・評価データ
│       ├── quantization/  # 離散格子、スケール、状態管理
│       ├── observation/   # Forward評価、格子・断面・摂動観測
│       ├── analysis/      # スペクトル、感度、相関、疎性
│       ├── geometry/      # 周期、非周期、境界、距離・基底
│       ├── surrogate/     # 曲面推定、確率場・事前分布
│       ├── search/        # 候補生成、探索、離散状態遷移
│       ├── training/      # 参照学習・提案学習のループ
│       └── common/        # 設定、seed、I/O、計測
├── configs/
│   ├── model/             # モデル構成
│   ├── data/              # 生成規則、分割
│   ├── quantization/      # ビット幅、スケール、対象行列
│   └── experiments/       # 実験ID別の完全な設定
├── experiments/
│   ├── E000/
│   │   └── run.py         # 実験固有の処理
│   └── E101/
│       └── run.py
├── notebooks/
│   └── colab_runner.ipynb # clone、依存導入、実験起動、結果確認
├── tests/                 # 共通コード・小規模回帰テスト
├── data/                  # 生成キャッシュ・取得データ（大容量はGit対象外）
├── runs/                  # 実行ごとの設定・結果・checkpoint
└── reports/
    ├── E000/
    │   ├── report.md      # 実験結果・結論
    │   ├── notes.md       # 実験中の時系列メモ
    │   └── figures/       # レポートに必要な図のみ
    └── E101/
        ├── report.md
        ├── notes.md
        └── figures/
```

## 2. コード配置

| 場所 | 責務 |
|---|---|
| src/ | 複数実験で再利用する処理 |
| experiments/ | 実験の組み合わせ・制御。固有コードのみ |
| configs/ | 条件・ハイパーパラメータ・データ生成設定 |
| notebooks/ | Colab用の薄い実行入口。研究ロジックを置かない |
| tests/ | 再現性、離散状態、Loss評価、曲面復元等の検証 |

同一の評価器・モデル・データ生成処理を共有する。方式ごとにTransformerを複製しない。

新しい方式は共通API（状態、観測、予測、候補選択、更新）を利用する。未採用の候補をすべて先行実装しない。

## 3. 実験IDと実行ID

- 実験ID：E000、E101等。実験計画上の仮説・目的と対応させる。
- 実行ID：UTC日時、seed、短い識別子を用いる。例 `20261217T120000Z_seed0_abc123`。
- 同じ実験IDの再試行・設定違いは別の実行IDとする。
- 目的や検証する仮説が変わる場合、新しい実験IDを割り当てる。
- 実行済みの結果・設定・checkpointを上書きしない。

実行結果の例：

```text
runs/E101/<run-id>/
├── config.yaml           # 解決済みの実行設定
├── metadata.json         # commit、seed、環境、データID、開始/終了、状態
├── metrics.jsonl         # 時系列・候補評価の指標
├── observations.npz      # 座標、Loss、観測/評価の区別
├── summary.json          # 最終結果、予算、参照元
├── checkpoints/          # 必要時のみ
├── figures/              # 実行時に生成したグラフ
└── execution.log         # 標準出力、エラー等
```

観測データには断面の基準checkpoint、対象パラメータ、軸・状態・スケール、データID、評価条件を含める。途中再開時に同じ観測を重複計上しない。

## 4. 実験記録

| 文書 | 更新タイミング | 内容 |
|---|---|---|
| docs/concept.md | 研究範囲の変更時 | 目的、前提、対象範囲 |
| docs/hypotheses-and-methods.md | 仮説・候補の変更時 | 仮説、方式ID、制約、候補 |
| docs/experiment-plan.md | 実験方針の変更時 | 実験の順序、評価条件 |
| docs/experiment-index.md | 新規実験・完了時 | ID、状態、仮説、レポート、要約 |
| docs/decisions.md | 方針決定時 | 決定、理由、根拠レポート、保留事項 |
| reports/<ID>/notes.md | 実験中 | 気づき、失敗、変更、追加仮説 |
| reports/<ID>/report.md | 比較・実験終了時 | 再現条件、結果、解釈、次の実験 |

notes.mdは追記型とする。日時、run-id、事実、解釈、TODOを区別する。失敗した試行も消さない。

レポートには採用結果だけでなく、対照方式・失敗条件・試行数を記録する。数値は実行結果を根拠とし、概念図と実測図を区別する。

実験一覧と決定ログは実験開始時に作成し、レポートから判断の根拠を追跡できるようにする。

## 5. Colabでの運用

1. リポジトリをclone、または作業ファイルを配置する。
2. 依存関係をセットアップする。
3. CPU/CUDAを実行設定で選ぶ。
4. 共通のCLIから実験IDと設定を指定して起動する。
5. 結果をrun-id単位で保存し、レポートを更新する。

ノートブックに実験の本体を持たせない。ローカルからも同じ実験スクリプトを起動できるようにする。

コマンドの設計例（未実装）：

```bash
python experiments/E101/run.py \
  --config configs/experiments/E101.yaml \
  --device auto \
  --output-root /content/drive/MyDrive/discrete-landscape/runs
```

Google Driveの利用は任意。利用しない場合はColab終了前に結果を退避する。小量の結果はローカルに保存してからまとめて転送してもよい。

## 6. Git管理

Gitに含める：ソースコード、設定、テスト、ノートブック（大きな出力は除く）、ドキュメント、レポート、必要な図、小容量の比較結果。

原則として含めない：大容量の生観測、全checkpoint、学習データのキャッシュ、依存環境、トークン等の秘密情報。

外部保存する成果物は、run-id、保存先（秘密情報を除く）、ファイル名、可能ならハッシュをレポートに記録する。

## 7. 実験の完了規則

- 再現に必要な設定と出力を保存した。
- 対照方式との比較条件を確認した。
- 実測結果、解釈、限界を分けてレポートに記録した。
- 仮説の支持・棄却・保留を記録した。
- 実験一覧と、必要に応じて決定ログを更新した。
