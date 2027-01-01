# E581 AdamW信号と即時丸め・カウンタ遷移

## 比較条件

16.9Mの固定格子で、現在の復号重みと勾配から同じAdamWの式で実数変位を計算した。
AdamW-SRは変位を隣接格子に確率的に丸めた。
AdamW-Counterは変位を幅16、閾値4のD-counterに入力し、閾値を越えたときにパルスを適用した。
いずれも行列masterを持たず、行列の一次・二次モーメントはFP32とした。
AdamWのbias correctionとweight decayを含む実数変位を既存のPyTorch AdamWに対照してCPUで確認した。

NormとbiasはE580で選定した同じINT4 Forward格子とFP32 masterのAdamWを使用した。
Hybrid P15と全体QATはE580から再利用した。
行列の固定格子、初期復号値、バッチ、データ順を揃え、AdamW-SRとAdamW-Counterの行列別丸め乱数は最終チェックポイントでも一致した。
seed 5480、1,304更新、8,003,964有効予測トークン、0.718392 PFLOPsを使用した。
検証の有効予測トークンは200,487だった。

## 検証品質

| 方式 | 1M PPL | 2M PPL | 4M PPL | 8M PPL | 8M NLL |
|---|---:|---:|---:|---:|---:|
| Hybrid P15 | 2,159.9 | 2,119.4 | 1,696.4 | 846.7 | 6.74135 |
| AdamW-SR | 2,105.5 | 2,091.8 | 1,446.9 | 669.3 | 6.50623 |
| AdamW-Counter | 2,106.5 | 2,073.3 | 2,066.3 | 1,045.2 | 6.95199 |
| 全体QAT | 2,104.6 | 2,090.0 | 1,736.6 | 597.5 | 6.39279 |

8MではAdamW-SRがHybrid P15より0.23512 nat低く、AdamW-Counterは同じ対照より0.21064 nat高かった。
AdamW-SRは全体QATから0.11344 nat、AdamW-Counterから0.44576 natの差に位置した。
AとBでは更新信号、weight decayと遷移の方式が異なるため、改善をAdamW信号の単独効果には帰属できない。
H100はAdamW信号を使う即時丸めが改善した範囲で限定支持とする。
H101は今回のAdamWの式と固定格子で品質差が出た範囲で支持し、カウンタによる蓄積はこの比較で品質を改善しなかった。

## 固定信号の診断

AdamW-Counterの8M評価直前の更新で抽出した128座標の同じ変位から計算すると、即時丸めの期待L1と仮想カウンタ状態の期待L1はいずれも約0.00620だった。
同じ座標の変位を固定し、32回の符号付き信号を64組に再生すると、コードの実変位は即時丸め13,330回、カウンタ46回だった。
初期カウンタは0とし、平均完了待ちは即時丸め6.32更新、カウンタ16.72更新だった。
これは固定信号列での挙動であり、学習中の勾配を一致させた本学習での測定ではない。

本学習の最終更新で、各行列要素の実変位絶対値の平均はAdamW-SRが 5.00780e-5、AdamW-Counterが 2.68718e-5 だった。
実変位二乗の平均はそれぞれ 4.4521e-8 と 3.8144e-7 だった。
変位の提案や勾配の軌跡も学習とともに分かれるため、実変位の二乗値だけからノイズ分散や品質差の原因は決定できない。
AdamW-Counterの入力クリップによるL1損失は、すべての測定区間で0だった。
B-clipの条件を満たさず、追加対照は実施しなかった。

## 実メモリと処理時間

| 方式 | 永続状態 MiB | ピークallocated MiB | ピークreserved MiB | warmup後の有効tokens/s | 学習処理秒 |
|---|---:|---:|---:|---:|---:|
| Hybrid P15 | 33.45 | 666.96 | 752.00 | 23,780.1 | 336.7 |
| AdamW-SR | 146.32 | 787.59 | 874.00 | 24,247.2 | 330.3 |
| AdamW-Counter | 162.45 | 803.71 | 888.00 | 23,862.8 | 335.5 |
| 全体QAT | 194.70 | 815.93 | 866.00 | 24,109.1 | 332.0 |

AdamW-SRとAdamW-Counterはどちらも一次・二次モーメントだけで135,266,304 bytesを使用した。
AdamW-SRの品質改善は、診断用のFP32状態を残す条件で得られた。
低ビット状態の選抜には使用せず、E582では同じP15のRMS証拠を供給して遷移則を比較する。

## 再現と保存

Colab Tesla T4、通常CUDA設定、コミット `981c634` で実行した。
データmanifestは `6f5431dbee7e336e4a4bd246e1e69a8a479b52014e82cf3d5b2316df0c92f1c7` である。
E580の参照2条件は `4fd292f` で実行した。

```bash
export PYTHONPATH=src:.
DRIVE=/content/drive/MyDrive/discrete-landscape-research
python -m experiments.E581.run --drive "$DRIVE" --cache /content/phase19-data --stage main \
  --selection "$DRIVE/runs/E580/session-logs/E580-main-4fd292f.json" \
  --output "$DRIVE/runs/E581/session-logs/E581-main-reproduced.json"
```

Driveの `runs/E581/<run-id>/` に設定、チェックポイントと座標サンプルを保存した。
再利用した対照、局所診断と参照run IDは [計測値](metrics.json) に記録した。
