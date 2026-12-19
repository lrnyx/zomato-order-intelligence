"""Train the challenger on CPU. Only access test orders after fixing the cutoff."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.neural_model import CancelMLP


@torch.no_grad()
def logits(model, x):
    model.eval()
    return model(x)


def cost(y, scores, threshold):
    _, fp, fn, _ = confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel()
    return (120 * fn + 15 * fp) * 1000 / len(y)


def evaluate(y, scores, threshold):
    _, fp, fn, tp = confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel()
    return dict(threshold=threshold, AP=average_precision_score(y, scores),
                ROC=roc_auc_score(y, scores), recall=tp/max(tp+fn, 1),
                precision=tp/max(tp+fp, 1), INR=cost(y, scores, threshold))


def train_model(x, y, vx, vy):
    width = x.shape[1]
    model = CancelMLP(width)
    manual = width*64 + 64 + 2*64 + 64*32 + 32 + 2*32 + 32 + 1
    library = sum(p.numel() for p in model.parameters())
    assert manual == library
    weight = (len(y) - y.sum()) / y.sum()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, threshold=0)
    batches = DataLoader(TensorDataset(x, y), batch_size=256, shuffle=True)
    history = []
    best = -1
    for epoch in range(1, 61):
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        total = 0
        for inputs, labels in batches:
            optimizer.zero_grad()
            output = model(inputs)
            loss = loss_fn(output, labels)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
        validation = logits(model, vx)
        ap = average_precision_score(vy, validation.sigmoid().numpy())
        history.append([epoch, total/len(y), ap, lr])
        scheduler.step(ap)
        if ap > best:
            best, best_epoch, saved = ap, epoch, validation.clone()
            torch.save(model.state_dict(), "models/cancel_mlp.pt")
        if epoch - best_epoch >= 8:
            break

    restored = CancelMLP(width)
    restored.load_state_dict(torch.load("models/cancel_mlp.pt", weights_only=True))
    recovered = logits(restored, vx)
    difference = (saved - recovered).abs().max().item()
    assert difference <= 1e-6
    table = pd.DataFrame(history, columns=["Epoch", "Loss", "Validation AP", "Learning rate"])
    stop = "Early stopping" if epoch-best_epoch >= 8 else "Epoch limit reached"
    summary = f"""The frozen B2 pipeline supplies {width} inputs. Hidden blocks use
64 and 32 units with batch normalization and ReLU. The final linear layer
returns a single logit. All linear weights use Kaiming initialization.
Counting weights, biases and trainable batch normalization scales and offsets gives
{width}×64 + 64 + 2×64 + 64×32 + 32 + 2×32 + 32 + 1 = {manual}.
PyTorch counted {library}. Running statistics are buffers.

Seed 42, stratified split of {len(y)} training and {len(vy)} validation orders.
B2 preprocessing already saw validation covariates during its full training fit.
This limits independence of the validation estimate. No test data entered fitting.
Adam minimized BCEWithLogitsLoss with training negative/positive weight {weight.item():.6f}
in shuffled batches of 256. ReduceLROnPlateau halves the rate after three
non-improving epochs. Rates below are those used during the epoch.

{table.to_markdown(index=False,floatfmt=(".0f",".7f",".7f",".8f"))}

{stop} at epoch {epoch} (patience 8, cap 60). Best AP {best:.7f} at epoch {best_epoch}.
Reloading models/cancel_mlp.pt into a fresh model changed validation logits
by at most {difference:.2e} (tolerance 1e-6)."""
    return restored, recovered.sigmoid().numpy(), summary


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(1)
    b2 = joblib.load("models/cancel_pipeline.joblib")
    cutoff = json.loads(Path("models/cancel_threshold.json").read_text())["threshold"]

    def tensor(rows):
        return torch.tensor(np.asarray(b2[:-1].transform(rows)), dtype=torch.float32)

    train = pd.read_csv("data/train.csv")
    fit, val = train_test_split(train, test_size=0.2, stratify=train.cancelled, random_state=42)
    model, scores, summary = train_model(tensor(fit), torch.tensor(fit.cancelled.to_numpy(),
                                        dtype=torch.float32), tensor(val), val.cancelled)
    threshold = min((i/100 for i in range(5, 96)), key=lambda t: cost(val.cancelled, scores, t))
    test = pd.read_csv("data/test.csv")
    baseline = evaluate(test.cancelled, b2.predict_proba(test)[:, 1], cutoff)
    previous = Path("reports/partB_cancel_risk.md").read_text()
    for key, digits in [("AP", 6), ("ROC", 6), ("threshold", 5), ("INR", 5)]:
        assert format(baseline[key], f".{digits}f") in previous
    challenger = evaluate(test.cancelled, logits(model, tensor(test)).sigmoid().numpy(), threshold)
    comparison = pd.DataFrame([baseline, challenger], index=[type(b2[-1]).__name__, "MLP"])
    print(summary, comparison.to_string(), sep="\n")
    cheaper = comparison.INR.idxmin()
    report = f"""# B3 · Neural cancellation challenger

Laranya Kandula · IITP-AIML-2601 · Review the interpretation before submission.

{summary}

## Same {len(test)} held-out orders

Minimize INR (120 × missed cancellations + 15 × false alerts) per order times
1,000. The MLP used only validation scores from the best epoch, sweeping
0.05 to 0.95 by 0.01 and taking the lowest cutoff on ties.
Validation minimum INR {cost(val.cancelled,scores,threshold):.2f}.
B2 retains its out-of-fold threshold. AP denotes average precision and ROC denotes ROC-AUC.

{comparison.to_markdown(floatfmt=".6f")}

## Serving recommendation

Serve {cheaper} under these error prices. It costs INR {abs(baseline['INR']-challenger['INR']):.2f}
less per 1,000 test orders. {comparison.AP.idxmax()} ranks cancellations best by AP.
Logistic coefficients are easier to audit than hidden activations. The MLP uses
fewer labeled training orders and class weighting can distort its probabilities.
Recheck alert volume and cost on future data before changing production decisions.
"""
    Path("reports/partB_neural_challenger.md").write_text(report)


if __name__ == "__main__":
    main()
