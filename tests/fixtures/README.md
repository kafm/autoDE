# CEC2022 scalar-reference outputs

`cec2022_scalar_reference.npz` contains candidate populations (`x_<function>_<dimension>`)
and their scalar-reference fitness values (`y_<function>_<dimension>`), captured before
replacing `cec2022/cec2022.py` with the vectorized implementation.

All 33 valid function/dimension combinations (2D, 10D, 20D) are included. Inputs use
NumPy seed 2022 and include random points, bounds, zero, component shifts, and
near-optimum perturbations. Regression tolerance: rtol=1e-10, atol=1e-7.
The original scalar-reference behavior is deliberately retained, including F3/F4/F7.

Original source: https://github.com/P-N-Suganthan/2022-SO-BO/blob/main/Python-CEC2022.zip

Scalar module SHA-256 before replacement (LF-normalized source): 2b913f6cb043a456f68c5e8cfa837d8ad8c20fd22e076bc894293654e1b37c81
