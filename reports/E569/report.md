# E569 約100Mモデルの学習と再開

## 目的と条件

E568の学習移行条件を満たす候補がなかったため、E569-AのsmokeでP15とFP32 AdamWの学習、P15の幅切替、チェックポイント復帰を検証した。
同じモデルとseed、E548のデータ順、文脈512、有効バッチ12を用いた。
モデルは既存のDecoderを12層、hidden 768、FFN 3,072、12 headsへ拡張した。
入力embeddingと出力行列は独立とし、実際のモデルは97,647,104パラメータだった。 [設定](../../configs/experiments/E569.json) [E568](../E568/report.md)

各方式で連続64更新と、32更新の保存状態から32更新を再開する系列を比較した。
P15では通常8Mで行う幅16から4への切替を、smoke用に180,000提示トークンへ前倒しした。
初回の標準CUDA設定で行ったAdamWでは、両系列の最終データ位置と乱数が一致したが、重みとオプティマイザ状態に差があった。
再現性の検証では両方式に共通してPyTorchの決定論的アルゴリズムとSDPAのmath実装を使用した。 [初回試行と再試行条件](notes.md)

## 64更新の結果

ColabのTesla T4では共通microbatch 4で全条件が動作した。
両方式で64更新、392,827有効予測トークンを処理し、200,487トークンの検証集合を評価した。
連続実行と32更新後の再開で、最終NLL、データ位置、CPU/CUDAの乱数、重みと学習状態が一致した。
P15についてはINT8コード、整数カウンタ、丸め乱数と切替後の幅4まで照合した。

P15は30更新目の184,130提示トークンで幅を切り替えた。
検証NLLは切替直前7.94195、直後8.13377、64更新時7.73154だった。
切替後の専用チェックポイントを保存し、整数の更新発火も確認した。
AdamWの64更新時の検証NLLは7.69043だった。

| 方式 | 実永続状態 MiB | peak allocated MiB | peak reserved MiB | warmup後の tokens/s |
|---|---:|---:|---:|---:|
| FP32 AdamW | 1,119.0 | 3,281.5 | 3,516.0 | 5,068 |
| P15 | 187.7 | 2,743.5 | 2,970.0 | 4,481 |

P15の実永続状態はAdamWより83.2%、ピークallocatedは16.4%小さかった。
時間は8更新のwarmupと検証・保存を除き、更新診断を含めて計測した。
表は決定論的な共通設定の64更新での値である。

## 判定

約100MでのP15の学習、幅切替、復帰と、今回の設定におけるメモリ差を確認した。
E568の移行条件を満たす候補がなく、8M以上のE569-Bは実施しなかった。
H87についてはP15の短い実行の成立性だけを確認した。 [E568](../E568/report.md)

## 実行と保存

PyTorch 2.14.1+cu130を使用した。
決定論的なAdamWは `a5aa6a2`、同じ方式と設定を照合してAdamWを再利用したP15は `65835e3` を使用した。

| 方式 | 32更新 | 32更新から再開 | 連続64更新 |
|---|---|---|---|
| FP32 AdamW | `20261231T080605Z-smoke-R0-5480-da12d6c8` | `20261231T080718Z-smoke-R0-5480-2aaa4671` | `20261231T080818Z-smoke-R0-5480-e2b37728` |
| P15 | `20261231T081246Z-smoke-D-counter-rms-5480-b6169df7` | `20261231T081427Z-smoke-D-counter-rms-5480-b74be5b0` | `20261231T081526Z-smoke-D-counter-rms-5480-bfa21892` |

```bash
export PYTHONPATH=src:.
DRIVE=/content/drive/MyDrive/discrete-landscape-research
python -m experiments.E569.run --drive "$DRIVE" --cache /content/phase16-data --stage smoke \
  --comparison "$DRIVE/runs/E568/session-logs/20261231-E568-confirmation-e9751d4.json" \
  --output "$DRIVE/runs/E569/session-logs/reproduced-smoke.json"
```

各runと初回の試行はDriveの `runs/E569` に保存した。
決定論的smokeの集計は `runs/E569/session-logs/20261231-E569-smoke-65835e3.json` にある。 [集計結果](metrics.json)
