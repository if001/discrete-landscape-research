# E580 Normとbiasの固定格子AdamW

## 比較条件

16,947,200パラメータのうち、Normとbiasのベクトル38,912要素の更新を比較した。
P15とHybridで行列26テンソルの固定格子、RMSとD-counter、パルス幅16、閾値4、強度0.05を揃えた。
ベクトルのForwardは両条件でINT4格子を使い、HybridだけがベクトルのFP32 masterをAdamWで更新した。
既存QATのSTE、学習率0.0003、8更新のwarmup、全ベクトルへのweight decay、masterの端点clampを使った。
参考の全体QATは同じ行列とベクトルの固定格子を使い、全パラメータにFP32 masterとAdamWを持つ。

ColabのT4上で初期の復号重みと検証NLLが3条件で一致した。
P15とHybridはパラメータ別の丸め乱数を使用し、最終チェックポイントで行列26テンソルの乱数状態が一致した。
seed 5480、文脈512、有効バッチ12、microbatch 4で1,304更新した。
8,003,964有効予測トークンと0.718392 PFLOPsを使い、200,487有効予測トークンで検証した。

## 検証結果

| 条件 | 1M PPL | 2M PPL | 4M PPL | 8M PPL | 8M NLL |
|---|---:|---:|---:|---:|---:|
| P15 | 2,150.8 | 2,116.4 | 1,797.7 | 997.9 | 6.90561 |
| Hybrid | 2,159.9 | 2,119.4 | 1,696.4 | 846.7 | 6.74135 |
| 全体QAT | 2,104.6 | 2,090.0 | 1,736.6 | 597.5 | 6.39279 |

8MのHybridはP15より0.16426 nat低く、PPLは15.1%低かった。
全体QATとP15のNLL差の約32.0%に相当する改善だった。
進行条件の0.05 natを超えたため、E581以後はHybridのベクトル更新を固定した。
H99は今回のseedと予算で支持された。
Normとbiasの個別寄与、およびAdamW内の各機能の寄与は未分離である。

## 実メモリと時間

| 条件 | 永続状態 MiB | ピークallocated MiB | ピークreserved MiB | warmup後の有効tokens/s | 学習処理秒 |
|---|---:|---:|---:|---:|---:|
| P15 | 33.08 | 666.96 | 752.00 | 20,921.9 | 383.1 |
| Hybrid | 33.45 | 666.96 | 752.00 | 23,780.1 | 336.7 |
| 全体QAT | 194.70 | 815.93 | 866.00 | 24,109.1 | 332.0 |

Hybridのベクトルmasterと最適化状態は467,148 bytesだった。
P15のベクトルコードとカウンタを置き換えた結果、永続状態は389,324 bytes増えた。
通常CUDA設定のピークallocatedの差は8 KiBだった。
処理速度と時間は各1試行の計測である。
候補と対照は行列演算量で揃え、量子化、乱数抽出、ベクトル最適化器の追加処理を別に扱った。

## 再現と保存

T4で実行したコミットは `4fd292f` である。対象データのmanifestは `6f5431dbee7e336e4a4bd246e1e69a8a479b52014e82cf3d5b2316df0c92f1c7` である。

```bash
export PYTHONPATH=src:.
DRIVE=/content/drive/MyDrive/discrete-landscape-research
python -m experiments.E580.run --drive "$DRIVE" --cache /content/phase19-data \
    --stage main --output "$DRIVE/runs/E580/session-logs/E580-main-reproduced.json"
```

設定、学習曲線とチェックポイントはDriveの `runs/E580/<run-id>/` に保存した。
全3行のrun IDと参照値は [計測値](metrics.json) に記録した。
