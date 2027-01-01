from lowbit_learning.lm.compute_accounting import DecoderCompute


def test_core_flops_counts_dense_and_causal_training_matrix_products():
    compute = DecoderCompute(layers=1, width=2, ff_width=3, vocab=5)
    snapshot = compute.snapshot(sequences=4, length=3)
    # Linear maps have 16 + 12 + 10 coefficients. QK and AV each use
    # 6 causal attention pairs per sequence and a hidden width of 2.
    linear = 6 * 4 * 3 * (16 + 12 + 10)
    attention = 6 * 2 * 4 * 6 * 2
    assert snapshot["input_tokens"] == 12
    assert snapshot["core_flops"] == linear + attention


def test_phase18_fixed_shape_budgets():
    small = DecoderCompute(6, 384, 1536, 8192)
    large = DecoderCompute(12, 768, 3072, 8192)
    assert large.snapshot(1304 * 12, 512)["core_flops"] == 4612567880171520
    assert small.snapshot(8373 * 12, 512)["input_tokens"] == 51443712
    assert small.flops_per_input_token(512) == 89667072
