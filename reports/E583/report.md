# E583 遷移履歴の独立seedと16M確認

## 独立seedの8M比較

E582で選定した遷移履歴方式とHybrid P15を、seed 5481で初期化から比較した。
16.9M、文脈512、有効バッチ12、microbatch 4とし、E580で決めたNormとbiasの処理を揃えた。
両方式を1,304更新、8,004,001有効予測トークンで評価した。
学習行列演算量は0.718392 PFLOPs、検証は200,487有効予測トークンだった。

| 方式 | 8M PPL | 8M NLL | ピークallocated MiB | 学習処理秒 |
|---|---:|---:|---:|---:|
| Hybrid P15 | 820.6 | 6.71005 | 667.21 | 337.4 |
| 遷移履歴 | 754.9 | 6.62662 | 668.50 | 352.3 |

独立seedでは遷移履歴方式のNLLがP15より0.08343 nat低かった。
seed 5480の改善0.10537 natと合わせ、両seedで0.05 natの条件を満たした。

## seed 5480の16M継続

E582の候補と対応P15、E580の格子QATを、それぞれの8Mチェックポイントから継続した。
候補とP15は8M評価の直後に幅16から4、強度0.05から0.2へ切り替え、両方の証拠カウンタcをリセットした。
候補の方向履歴hは維持した。
切替チェックポイントを読み取り、26行列の重みコードが両条件で変わらず、候補の方向履歴もすべて保たれたことを確認した。
切替直前と直後の検証NLLは、両条件でそれぞれ一致した。

2,607更新、16,001,715有効予測トークン、1.436234 PFLOPsまで比較した。
表のメモリと時間は8Mから16Mの継続区間の実測である。

| 方式 | 16M PPL | 16M NLL | ピークallocated MiB | 継続学習処理秒 |
|---|---:|---:|---:|---:|
| Hybrid P15 | 514.9 | 6.24402 | 669.09 | 338.5 |
| 遷移履歴 | 462.0 | 6.13562 | 666.63 | 352.2 |
| 格子QAT | 324.6 | 5.78245 | 817.80 | 333.2 |

遷移履歴方式のNLLはHybrid P15より0.10840 nat低かった。
格子QATとの差は0.35317 natで、もとの差0.46157 natから23.5%縮まった。
候補のピークallocatedは、同じバッチ、FP32累積の格子QATより151.18 MiB低かった。
E564の現行P15繰り込み版はseed 5480の16M PPLが522.3だったが、ベクトル更新、丸め乱数と切替処理が異なるため参考値にとどめる。

## 判定

H104は8Mの独立seedでの再現と、seed 5480の16Mまでの改善の範囲で支持した。
16Mでは候補の性能と実ピークVRAMはP15および格子QATとの進行条件の一部を満たした。
QATとの差0.15 nat以内、または差の50%以上の縮小という品質条件は満たさず、約4.613 PFLOPsへの延長を見送った。
E584は独立seedで確認済みの遷移履歴則を対象として、BF16累積との組み合わせを検証する。

## 再現と保存

Tesla T4、通常CUDA設定で実行した。
独立seedと16M継続のコードは `93c371a`、データmanifestは `6f5431dbee7e336e4a4bd246e1e69a8a479b52014e82cf3d5b2316df0c92f1c7` である。

```bash
export PYTHONPATH=src:.
DRIVE=/content/drive/MyDrive/discrete-landscape-research
python -m experiments.E583.run --drive "$DRIVE" --cache /content/phase19-data \
  --selection "$DRIVE/runs/E582/session-logs/E582-main-2c4cc23.json" \
  --diagnosis "$DRIVE/runs/E581/session-logs/E581-main-981c634.json" \
  --output "$DRIVE/runs/E583/session-logs/E583-main-reproduced.json"
```

実行条件、検証曲線とチェックポイントはDriveの `runs/E583/<run-id>/` にある。
長期移行判定、切替直後の照合とrun IDを [計測値](metrics.json) に記録した。
