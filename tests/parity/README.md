# Parity suite: oxidrain vs real drain3 0.9.11

The reference runs in its own venv, as a subprocess (`ref_run.py`, `ref_snapshot.py`). The two libraries are never imported into the same process.

## Setup (once)

```sh
mkdir -p .ref && printf 'setuptools<78\n' > .ref/build-constraints.txt   # drain3 sdist needs it (Drain3 #106)
mk() { uv venv -q --allow-existing -p "$2" ".ref/$1" && \
       uv pip install -q -p ".ref/$1" --build-constraints .ref/build-constraints.txt --no-deps \
       "drain3==0.9.11" "$3" "$4"; }
mk r1 3.10 "jsonpickle==1.5.1" "cachetools==4.2.1"   # pinned stack, flat JSON
mk r2 3.11 "jsonpickle==1.5.1" "cachetools==4.2.1"   # pinned stack, py/state-wrapped JSON
mk r3 3.13 "jsonpickle>=4"     "cachetools>=8"       # current stack, flat JSON
sh scripts/fetch_loghub.sh           # 16 Loghub-2k datasets
python scripts/gen_edge_dataset.py   # adversarial Edge_2k.log (already committed)
```

## Run

```sh
pytest tests/parity                                    # r1 only
OXIDRAIN_PARITY_STACKS=r1,r2,r3 pytest tests/parity     # all stacks
```

## What is compared

- `test_parity.py`: for every config × dataset:
  - `add_log_message` results (all 5 keys) and `match` under all 3 strategies
  - `extract_parameters`, `get_clusters_ids_for_seq_len`, `clusters_counter` and `print_tree` text
  - persist configs attach a persistence handler, so Drain3's LRU reset on save is exercised
- `test_snapshot_interop.py`: drain3 snapshot → oxidrain, and oxidrain snapshot → drain3. Continuation output must be identical, compressed and not.

## Datasets

The logs come from [Loghub](https://github.com/logpai/loghub), which makes them available for research or academic work.
They are downloaded, not redistributed here. Citation: Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu.
*Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics.* ISSRE, 2023.
