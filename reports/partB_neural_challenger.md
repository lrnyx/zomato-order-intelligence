# B3 · Neural cancellation challenger

Laranya Kandula · IITP-AIML-2601 · Review the interpretation before submission.

The frozen B2 pipeline supplies 31 inputs. Hidden blocks use
64 and 32 units with batch normalization and ReLU. The final linear layer
returns a single logit. All linear weights use Kaiming initialization.
Counting weights, biases and trainable batch normalization scales and offsets gives
31×64 + 64 + 2×64 + 64×32 + 32 + 2×32 + 32 + 1 = 4353.
PyTorch counted 4353. Running statistics are buffers.

Seed 42, stratified split of 7654 training and 1914 validation orders.
B2 preprocessing already saw validation covariates during its full training fit.
This limits independence of the validation estimate. No test data entered fitting.
Adam minimized BCEWithLogitsLoss with training negative/positive weight 14.277445
in shuffled batches of 256. ReduceLROnPlateau halves the rate after three
non-improving epochs. Rates below are those used during the epoch.

|   Epoch |      Loss |   Validation AP |   Learning rate |
|--------:|----------:|----------------:|----------------:|
|       1 | 1.3516352 |       0.1701077 |      0.00100000 |
|       2 | 1.1916437 |       0.1996575 |      0.00100000 |
|       3 | 1.1312946 |       0.2232446 |      0.00100000 |
|       4 | 1.0965474 |       0.2430449 |      0.00100000 |
|       5 | 1.0650731 |       0.2465262 |      0.00100000 |
|       6 | 1.0404812 |       0.2499643 |      0.00100000 |
|       7 | 1.0205886 |       0.2650481 |      0.00100000 |
|       8 | 1.0018772 |       0.2762158 |      0.00100000 |
|       9 | 0.9844076 |       0.2829231 |      0.00100000 |
|      10 | 0.9717932 |       0.2709834 |      0.00100000 |
|      11 | 0.9609828 |       0.2805661 |      0.00100000 |
|      12 | 0.9485506 |       0.2837767 |      0.00100000 |
|      13 | 0.9309183 |       0.2827304 |      0.00100000 |
|      14 | 0.9175548 |       0.2814291 |      0.00100000 |
|      15 | 0.9092628 |       0.2857618 |      0.00100000 |
|      16 | 0.8892691 |       0.2905286 |      0.00100000 |
|      17 | 0.8788573 |       0.2889271 |      0.00100000 |
|      18 | 0.8675394 |       0.2750619 |      0.00100000 |
|      19 | 0.8533956 |       0.2767222 |      0.00100000 |
|      20 | 0.8371228 |       0.2669094 |      0.00050000 |
|      21 | 0.8344795 |       0.2767776 |      0.00050000 |
|      22 | 0.8272964 |       0.2723532 |      0.00050000 |
|      23 | 0.8221162 |       0.2715854 |      0.00025000 |
|      24 | 0.8142749 |       0.2742519 |      0.00025000 |

Early stopping at epoch 24 (patience 8, cap 60). Best AP 0.2905286 at epoch 16.
Reloading models/cancel_mlp.pt into a fresh model changed validation logits
by at most 0.00e+00 (tolerance 1e-6).

## Same 2392 held-out orders

Minimize INR (120 × missed cancellations + 15 × false alerts) per order times
1,000. The MLP used only validation scores from the best epoch, sweeping
0.05 to 0.95 by 0.01 and taking the lowest cutoff on ties.
Validation minimum INR 5352.66.
B2 retains its out-of-fold threshold. AP denotes average precision and ROC denotes ROC-AUC.

|                    |   threshold |       AP |      ROC |   recall |   precision |         INR |
|:-------------------|------------:|---------:|---------:|---------:|------------:|------------:|
| LogisticRegression |    0.100000 | 0.335988 | 0.806116 | 0.598726 |    0.216590 | 5292.642140 |
| MLP                |    0.610000 | 0.284033 | 0.775708 | 0.566879 |    0.210900 | 5499.581940 |

## Serving recommendation

Serve LogisticRegression under these error prices. It costs INR 206.94
less per 1,000 test orders. LogisticRegression ranks cancellations best by AP.
Logistic coefficients are easier to audit than hidden activations. The MLP uses
fewer labeled training orders and class weighting can distort its probabilities.
Recheck alert volume and cost on future data before changing production decisions.
