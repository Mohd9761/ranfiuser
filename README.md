# RanFiUser generator

Code that generates **RanFiUser** (Ransomware File User), a synthetic, labelled corpus of per-user file-system activity for ransomware-detection research, together with the experiment scripts used with it.

The corpus itself is published on Kaggle: https://www.kaggle.com/datasets/mohd9761/ranfiuser

## Layout

| Path | Content |
|---|---|
| `config/hosts.yaml`, `config/ransomware_profiles.yaml` | the two files that define the corpus (hosts, roles, ransomware families) |
| `src/dtsim/` | the generator, feature extraction, validation and the models |
| `scripts/run_simulation.py` | end-to-end generation of events and windowed features |
| `scripts/run_model1.py`, `run_model2.py`, `run_ablation.py`, ... | experiment scripts |

## Regenerate the corpus

```bash
pip install -r requirements.txt
python scripts/run_simulation.py --days 6 --windows 1 5 --out dataset
```

The run is seeded; the seed, the injected episodes and the SHA-256 of every output file of the published corpus are in `metadata.json` on Kaggle. No malware is executed: ransomware behaviour is emulated as file-system events.

The benchmark scripts (`run_benchmark_ransmap.py`, `build_ransmap_windows.py`, ...) need the public RanSMAP dataset, which is not included here.

## Licence

MIT for the code. Copyright of the corpus belongs to the authors.
