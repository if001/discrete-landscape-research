# E584 遷移履歴方式とBF16勾配累積

## 比較条件

E583で独立seedの改善を確認した遷移履歴方式に、E579で用いたBF16分離勾配累積を組み合わせた。
同じ16.9Mモデル、HybridのNormとbias、固定格子、seed 5480とパラメータ別丸め乱数を使用した。
有効バッチは12系列、microbatchは4系列だった。
Forward、Backward、最終勾配とRMSの計算をFP32で行い、BF16はmicrobatch間の部分和の保持に使用した。

行列それぞれの最終勾配が確定した時点で遷移を適用した。
Backwardが参照するFP32復号重みは維持し、整数コードと有限状態だけを更新した。
ベクトルのAdamW更新はBackward完了後にまとめて行った。
行列のコードと状態は33,816,576 bytesで両条件に共通だった。

## FP32の照合と短期計測

決定論的CUDA設定で、通常のFP32累積とFP32分離累積を32更新まで照合した。
固定勾配サンプル、学習状態、データ位置、CPUとCUDAの乱数、検証NLLが一致した。
16更新で保存して再開した分離版も、連続32更新の分離版と一致した。
最初のスモークはCUDAのヒストグラム実装が決定論的設定に対応せず停止したため、照合用の状態集計に整数ごとのカウントを使用した。

通常CUDA設定の内訳計測では、32更新目の第3 microbatchのForward直後に、通常FP32の保持勾配64.65 MiBがBF16累積32.32 MiBに置き換わった。
同時に保持した復号重みは64.65 MiB、Backward用保存量は286.52 MiBで同じだった。
BF16の固定勾配サンプルにおけるFP32参照とのcosine最小値は0.99999699、相対L2誤差の最大値は0.255%だった。

## 8Mの品質、実メモリと時間

| 累積方式 | 1M PPL | 2M PPL | 4M PPL | 8M PPL | ピークallocated MiB | ピークreserved MiB | warmup後の有効tokens/s | 学習処理秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 通常FP32累積 | 2,146.0 | 2,064.8 | 1,477.4 | 748.0 | 715.63 | 800.00 | 22,693.4 | 352.8 |
| BF16分離累積 | 2,142.5 | 2,073.9 | 1,512.2 | 756.0 | 680.25 | 740.00 | 23,407.0 | 342.1 |

主比較は診断用の内訳フックなしで実行した。
両条件は1,304更新、8,003,964有効予測トークン、0.718392 PFLOPsまで完走した。
検証は同じ200,487有効予測トークンを使った。
最終チェックポイントのパラメータ別の丸め乱数状態は両条件で一致した。

BF16版で検証NLLが0.01073 nat増え、PPL比は1.01079だった。
ピークallocatedは35.38 MiB（4.94%）減少した。
PPL比1.05以内と実ピーク削減をともに満たした。
時間は各1試行の測定である。
行列演算量から型変換の処理は除き、2回の部分和保存と復号で各方向に約4.42×10¹⁰要素を変換した。
GPUの物理転送量と実行命令数は未計上である。

## 判定と保存

H105は16.9M、seed 5480、8Mの範囲で支持した。
遷移履歴の低ビット状態と、BF16の累積保持を両立できた。
より長い計算量や大規模モデルで同じ品質差と削減率になるかは未検証である。

Colab Tesla T4、PyTorch 2.14.1+cu130、コミット `edaf3f0` で実行した。
データmanifestは `6f5431dbee7e336e4a4bd246e1e69a8a479b52014e82cf3d5b2316df0c92f1c7` である。

```bash
export PYTHONPATH=src:.
DRIVE=/content/drive/MyDrive/discrete-landscape-research
python -m experiments.E584.run --drive "$DRIVE" --cache /content/phase19-data \
  --selection "$DRIVE/runs/E582/session-logs/E582-main-2c4cc23.json" \
  --confirmation "$DRIVE/runs/E583/session-logs/E583-main-93c371a.json" \
  --output "$DRIVE/runs/E584/session-logs/E584-main-reproduced.json"
```

設定、曲線、チェックポイントとストレージ内訳は `runs/E584/<run-id>/` に保存した。
照合結果の原本はDriveの `runs/E584/session-logs/E584-main-edaf3f0.json` にある。 [計測値](metrics.json)
