# Federated Learning for Privacy-Preserving Healthcare AI

Trains a chest X-ray classifier across simulated hospitals **without ever
centralizing patient images** — real FedAvg federated learning (McMahan
et al., 2017) via [Flower](https://flower.ai/), with a deliberately
non-IID data split across hospitals (real institutions don't see identical
patient populations) and a real centralized-training comparison to show
what the privacy guarantee costs in accuracy. Aligned with Sorbonne's
SCAI health-medicine research pillar and its Health Data Warehouse
partnership with AP-HP, which deals with exactly this constraint (data
that legally/ethically can't leave the hospital that generated it).

## Why this matters, specifically

Medical data is usually legally restricted from leaving the institution
that collected it (GDPR, HIPAA, hospital data governance). Federated
learning lets multiple hospitals collaboratively train a shared model
without pooling raw patient data anywhere — each hospital trains locally
and only shares model weight updates. This repo demonstrates the actual
mechanism, not just the concept: `src/client.py`'s `fit()` method
literally never returns or transmits image data, only `state_dict()`
values.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Reuses the real 190-image chest X-ray training set from the companion
`medical-xai` project (ieee8023/covid-chestxray-dataset), split
**non-uniformly** across 3 simulated hospitals — see
[Non-IID partitioning](#non-iid-partitioning) below.

## Usage

```bash
# Federated simulation (3 hospitals, FedAvg)
python -m src.simulate --mode federated --num-hospitals 3 --num-rounds 10

# Centralized baseline for comparison (same data, pooled)
python -m src.simulate --mode centralized --num-rounds 10

# Both, one after another
python -m src.simulate --mode both
```

## Non-IID partitioning

`src/data.py` deliberately skews the class distribution per hospital
(hospital A sees mostly COVID cases, hospital C sees mostly non-COVID —
plausible for, say, an outbreak-era ICU vs. a general clinic) rather than
an easy random/uniform split, since uniform splits make federated
learning look artificially easy.

**Real partition from this repo's run:**

| Hospital | COVID | Non-COVID | Total |
|---|---|---|---|
| A | 48 | 16 | 64 |
| B | 32 | 31 | 63 |
| C | 16 | 47 | 63 |

### Real results (this repo, this run)

**Federated (3 hospitals, FedAvg, 8 rounds, 2 local epochs/round):**

| Round | Global val accuracy |
|---|---|
| 1 | 51.1% |
| 4 | **70.2%** (best) |
| 5 | 59.6% |
| 8 | 68.1% |

**Centralized baseline (same 190 images, pooled, 8 epochs):**

| Epoch | Val accuracy |
|---|---|
| 1 | 53.2% |
| 4 | **74.5%** (best) |
| 8 | 66.0% |

**The gap**: centralized best 74.5% vs. federated best 70.2% — a real,
modest ~4-point accuracy cost for never pooling the data, consistent with
the general pattern reported in FL literature (federated learning
typically trades some accuracy, especially with non-IID data and limited
rounds, for the privacy guarantee). Both numbers are noisy round-to-round
given the small 47-image validation set — expected and reported honestly,
not smoothed over.

## Testing

```bash
python -m pytest tests/test_pipeline.py -v
```

4 tests, all passing: verifies the non-IID skew is actually present (not
just claimed), verifies partitions cover all data without overlap or
loss, verifies model parameter serialization round-trips correctly
(critical — a bug here would silently corrupt federated aggregation), and
verifies a client's local training step actually runs and produces a
finite loss.

## Extending toward real privacy guarantees

What's implemented here is the **architectural** privacy mechanism (raw
data never leaves the client) — real deployments typically add:

- **Differential privacy**: clip and add calibrated noise to each
  client's weight updates before sending them, so even the aggregated
  model can't be reverse-engineered to leak individual patient data
  (e.g. via the [Opacus](https://opacus.ai/) library).
- **Secure aggregation**: cryptographic protocols so the server can
  compute the average of client updates without seeing any individual
  client's update in the clear.

Both are real, substantial additions — flag if you want either built out
as a follow-up rather than claimed without implementation.

## License

MIT — see `LICENSE`. X-ray data reused from the `medical-xai` project;
see that repo's README for the original dataset's license terms.
