Federated Learning for Privacy-Preserving Healthcare AI

Trains a chest X-ray classifier across simulated hospitals without ever putting patient images in one place. It uses FedAvg federated learning (McMahan et al., 2017) with Flower, a non-IID data split across hospitals (real hospitals do not see the same patient populations), and a centralised training baseline to show how much accuracy the privacy protection costs.

Why this matters

Medical data is usually not allowed to leave the institution that collected it, because of laws such as GDPR and HIPAA and hospital data rules. Federated learning lets several hospitals train one shared model without pooling raw patient data. Each hospital trains locally and only shares model weight updates. This repo shows the actual mechanism, not only the idea: the fit() method in src/client.py never returns or sends image data, only state_dict() values.

Setup
bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
Dataset

Uses the 190-image chest X-ray training set from the medical-xai project (ieee8023/covid-chestxray-dataset), split unevenly across 3 simulated hospitals. See Non-IID partitioning below.

Usage
bash
# Federated simulation (3 hospitals, FedAvg)
python -m src.simulate --mode federated --num-hospitals 3 --num-rounds 10

# Centralised baseline for comparison (same data, pooled)
python -m src.simulate --mode centralized --num-rounds 10

# Both, one after the other
python -m src.simulate --mode both
Non-IID partitioning

src/data.py skews the class balance on purpose for each hospital. Hospital A sees mostly COVID cases and hospital C sees mostly non-COVID cases, like an ICU during an outbreak compared with a general clinic. A random, even split would make federated learning look easier than it really is.

Partition used in this run:

Hospital	COVID	Non-COVID	Total
A	48	16	64
B	32	31	63
C	16	47	63
Results

Federated (3 hospitals, FedAvg, 8 rounds, 2 local epochs per round):

Round	Global val accuracy
1	51.1%
4	70.2% (best)
5	59.6%
8	68.1%

Centralised baseline (same 190 images, pooled, 8 epochs):

Epoch	Val accuracy
1	53.2%
4	74.5% (best)
8	66.0%

The gap: the best centralised accuracy is 74.5% and the best federated accuracy is 70.2%, so keeping the data separate costs about 4 points. This fits the general pattern in the federated learning literature, where some accuracy is traded for privacy, especially with non-IID data and few rounds. Both results move a lot between rounds because the validation set has only 47 images.

Testing
bash
python -m pytest tests/test_pipeline.py -v

4 tests, all passing. They check that the non-IID skew is really present, that the partitions cover all the data with no overlap or loss, that model parameters convert to and from the transfer format correctly (a bug here would silently break federated averaging), and that a client's local training step runs and gives a finite loss.

Future work

This repo implements the architectural privacy mechanism, meaning raw data never leaves the client. Real deployments usually add:

Differential privacy: clip each client's weight update and add calibrated noise before sending it, so the final model cannot be used to recover individual patient data (for example with Opacus).
Secure aggregation: cryptographic protocols that let the server compute the average of the client updates without seeing any single client's update.
License

MIT, see LICENSE. X-ray data comes from the medical-xai project; see that repo's README for the original dataset's license terms.
