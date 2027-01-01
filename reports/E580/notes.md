# E580 実験ノート

- 行列の乱数系列をパラメータごとに固定し、P15対照を新規に実行する。Hybridでベクトルの乱数抽出を外しても行列の系列は同じである。
- HybridはINT4に丸めたベクトルのForward勾配をSTEでFP32 masterに渡す。既存QATと同じAdamW、端点clamp、全ベクトルのweight decayと8更新warmupを適用する。
