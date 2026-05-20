# Digital Twin FRL Project

Project nay refactor tu `../digital_twin/digital_twin_full_pipeline.ipynb` va bam theo paper `../paper/Digital_Twin.pdf`: **Digital Twin Enhanced Federated Reinforcement Learning With Lightweight Knowledge Distillation in Mobile Networks**.

## Paper Method Mapping

- End-edge-cloud Digital Twin FRL: `digital_twin/orchestrator.py`, `federated/orchestration.py`
- DQN client selection: `DQNClientSelector`
- DDPG dynamic aggregation window: `DDPGAggregationController`
- Lightweight local training: pruning + bidirectional distillation in `federated/client.py`
- Local conditional generator / discriminator: `models/generator.py`
- Global generator aggregation + split encoder/classifier aggregation: `federated/server.py`
- LCSMC backbone from notebook: `models/lcsmc_net.py`

## Data Protocol

Protocol da chot de so sanh cong bang giua MNAS, FedHQ, Digital Twin:

1. Load dataset.
2. Split global train/test truoc, mac dinh 80/20.
3. Chi partition non-IID Dirichlet tren train set cho clients.
4. Client train tren `client_train`.
5. Sau moi round aggregation, evaluate server global model tren **global held-out test**.

Distribution artifacts duoc luu tai:

```text
outputs/digital_twin/distribution/seed_42/test_ratio_0.20/dirichlet_alpha_0.5/clients_10/
  global_train_indices.npy
  global_test_indices.npy
  client_train_indices.npz
  client_train_split_summary.csv
  partition_integrity.csv
  metadata.csv
```

Dung `--distribution-dir` de tai su dung cung mot split/partition cho method khac.

## Install

```bash
cd digital_twin_prj
python -m pip install -r requirements.txt
```

Dataset mac dinh:

```text
./datasets/road_multi_label.csv
```

Neu dataset nam o repo root `../datasets/road_multi_label.csv`, resolver van co gang tim tu parent repo. Ban cung co the truyen truc tiep:

```bash
python -m runner.run_experiment --data-path ../datasets/road_multi_label.csv
```

## Run One Scenario

```bash
cd digital_twin_prj
python -m runner.run_experiment --num-clients 10 --rounds 100
python -m runner.run_experiment --num-clients 20 --rounds 100
python -m runner.run_experiment --num-clients 50 --rounds 100
```

Smoke test nhanh:

```bash
python -m runner.run_experiment \
  --num-clients 10 --rounds 2 \
  --max-samples 100 --num-workers 0 \
  --batch-size 32 --eval-batch-size 64 \
  --output-dir /private/tmp/digital_twin_smoke
```

## Run All

`run_experiment` chay mot scenario. `run_all` chay lan luot 10, 20, 50 clients.

```bash
python -m runner.run_all --rounds 100
```

## Resume

Neu da chay xong round 25 va checkpoint ton tai:

```text
outputs/digital_twin/checkpoints/clients_10/round_025_server.pt
```

Thi chay tiep:

```bash
python -m runner.run_experiment \
  --num-clients 10 \
  --rounds 100 \
  --resume-from-round 25 \
  --distribution-dir outputs/digital_twin/distribution/seed_42/test_ratio_0.20/dirichlet_alpha_0.5/clients_10 \
  --output-dir outputs/digital_twin
```

Resume se validate `num_clients`, `seed`, train/test protocol, batch size, local epochs, test ratio, max samples, alpha Dirichlet va model config. Metrics sau round resume se duoc prune truoc khi append tiep.

## Outputs

```text
outputs/digital_twin/
  checkpoints/clients_10/round_001_server.pt
  metrics/clients_10/round_metrics.csv
  metrics/clients_10/round_metrics.jsonl
  metrics/clients_10/classification_reports/round_001.json
  metrics/clients_10/confusion_matrices/round_001.npy
  metrics/clients_10/confusion_matrices/round_001.csv
  metrics/clients_10/confusion_matrices/round_001.png
  plots/clients_10/
  summaries/summary.json
  logs/experiment.log
```

Mac dinh `rounds=100`, va vi evaluate sau moi aggregation nen mot scenario co 100 evaluation records.

## Tests

```bash
cd digital_twin_prj
PYTHONPATH=. python -m compileall -q .
python -m pytest tests -q
```

## Notes

Implementation nay giu cac thanh phan chinh cua notebook nhung doi evaluation protocol tu full union/in-sample sang global held-out test de dung yeu cau benchmark chung. DQN/DDPG trong notebook/paper duoc trien khai nhu mot controller thuc dung; neu can huan luyen RL agent day du hon, co the mo rong `DigitalTwinOrchestrator` ma khong can doi data/model/checkpoint layers.
