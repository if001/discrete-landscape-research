# E574 勾配の保持と実行時メモリ

## 目的と比較

H93を検証するため、97.6Mの学習で勾配が実行時VRAMをどの程度占めるかと、有効バッチの更新則を保ったまま逐次解放できるかを調べた。
実行時内訳はE572と同じT4、通常CUDA設定、文脈512、有効バッチ12、microbatch 4のAdamWとP15で測った。
永続GPUストレージ、復号重み、勾配、Backward用保存テンソルを同じ時点で記録し、ストレージを重複計上しないようにした。
残りのallocatedとallocatorのreservedを別に記録した。 [設定](../../configs/experiments/E574.json) [計測方法](notes.md)

逐次解放の同等性検証は、P15の通常バッチ更新と最終microbatchでの蓄積完了フックを、同じパラメータ別丸め乱数と決定論的なCUDA設定で比較した。
有効バッチの3つのmicrobatchのうち、最初の2つではコードとカウンタを更新しない。
最終microbatchでは、各勾配が確定してから対応するコードとカウンタを更新し、FP32復号重みはBackward終了まで保持した。

## 実行時メモリの内訳

通常CUDA設定で両方式を32更新し、196,410有効予測トークンを処理した。
次の表は32更新目の第3 microbatchのForward直後に共存していたGPUストレージである。
PyTorchがBackward用に保存したテンソルには、パラメータや入力とストレージを共有する場合があるため、永続状態、復号重み、勾配を先に計上し、残りを保存領域に含めた。

| 方式 | GPU永続状態 MiB | FP32復号 MiB | 勾配 MiB | Backward用保存 MiB | その他 MiB | allocated MiB |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 1,118.98 | 0.00 | 372.49 | 941.55 | 92.96 | 2,525.98 |
| P15 | 187.75 | 372.49 | 372.49 | 941.55 | 109.73 | 1,984.01 |

両方式で、最初のmicrobatchのBackward直後に、全パラメータ分のFP32勾配372.49 MiBが揃った。
P15では第3 microbatchのBackward直後に、保存領域は0 MiBになり、復号と勾配は残った。
バッチ更新直後には勾配を解放した。
計測区間のCUDAピークallocatedはAdamW 2,656.22 MiB、P15 2,118.00 MiBで、対応するpeak reservedは2,822 MiBと2,300 MiBだった。
これらはallocatorの区間最大値であり、表の各カテゴリの最大値の和とは区別した。

## 最終microbatchでの勾配解放

単体テストではCPUとGPUの各1件で、通常版、逐次版、保存後に再開した逐次版の状態が一致した。
97.6Mでも決定論的なCUDA設定で32更新を比較した。
観測した固定勾配サンプルの最大絶対差は0だった。
通常版と逐次版の重みコード、カウンタ、更新集計、データ位置、CPU/CUDAの乱数、パラメータ別丸め乱数、検証NLLが一致した。
逐次版を16更新で保存して再開した場合も、連続32更新と同じ状態に達した。

| 計測点 | 通常版の勾配 MiB | 逐次版の勾配 MiB |
|---|---:|---:|
| 32更新目・第2 microbatchのBackward直後 | 372.49 | 372.49 |
| 32更新目・第3 microbatchのForward直後 | 372.49 | 372.49 |
| 32更新目・第3 microbatchのBackward直後 | 372.49 | 0.00 |
| 32更新目・有効バッチ更新直後 | 0.00 | 0.00 |

決定論的な共通設定でのピークallocatedは、通常版2,738.80 MiB、逐次版2,739.92 MiBだった。
第2 microbatchまでに勾配全体が揃い、次のForwardでBackward用保存テンソルと共存するため、最終Backwardの後だけ勾配を解放しても総ピークは下がらなかった。
P15の逐次解放は短期の更新同等性と復帰の範囲で成立したが、全勾配の同時保持を避ける方式としては未達だった（H93の限定支持）。

## 計測処理の影響

通常CUDA設定で、内訳フックを付けない同じ32更新も実行した。
計測付きと通常runnerのピークallocatedは、両方式でそれぞれ一致した。
学習処理時間はAdamWで44.15秒と43.27秒、P15で48.92秒と48.89秒だった。各方式1試行で、検証・保存は除いた。
通常runnerのAdamWの最終NLLは計測付きの条件と約0.000007異なった。厳密な更新と復帰の照合には決定論的設定のBを使用した。

## 再現と保存

Colab Tesla T4、PyTorch 2.14.1+cu130を使用した。
内訳Aと逐次処理Bは `83edcaa`、内訳フックなしの対照は `7e165b1` を使用した。

```bash
export PYTHONPATH=src:.
DRIVE=/content/drive/MyDrive/discrete-landscape-research
for stage in A B A-control; do
    python -m experiments.E574.run --drive "$DRIVE" --cache /content/phase17-data --stage "$stage" \
        --output "$DRIVE/runs/E574/session-logs/reproduced-${stage}.json"
done
```

各runの `memory-profile.json` に計測位置のストレージ内訳とBの固定勾配サンプルを保存した。
通常版、逐次版、再開版の更新統計は32更新目で一致した。
チェックポイントと設定、参照対照はDriveの `runs/E574/<run-id>/` にある。 [計測値とrun ID](metrics.json)
