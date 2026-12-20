# Discrete Landscape Research

固定した小規模Transformerの離散重み空間を観測し、曲面の統計的・幾何学的性質と最適化・重み更新への応用を検証する。

## ドキュメント

- [研究コンセプト](docs/concept.md)
- [仮説・方式候補](docs/hypotheses-and-methods.md)
- [実験計画](docs/experiment-plan.md)
- [リポジトリ構成・実験管理](docs/repository-layout.md)
- [Colab 実験成果物の Google Drive 保存](docs/drive-storage.md)
- [実験一覧](docs/experiment-index.md)
- [決定ログ](docs/decisions.md)
- [Codex向け作業規則](AGENTS.md)
- [実験レポートテンプレート](docs/templates/experiment-report.md)

## 開始方法

リポジトリを Colab のランタイムに配置し、PyTorch と NumPy が使える Python 環境でリポジトリのルートから実行する。

```bash
python -m unittest discover -s tests -v
python experiments/E000/run.py --device cpu --smoke
python experiments/E000/run.py --device cpu
```

CUDA を使う場合は `--device cuda` を指定する。
引数を省略すると結果は `runs/E000/<run-id>/` に出力される。
Colab で保持する実験成果物は [Drive の保存手順](docs/drive-storage.md) に従って出力する。
初回パイロットの条件と結果は [E000 レポート](reports/E000/report.md) にまとめた。
