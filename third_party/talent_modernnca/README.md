# Vendored ModernNCA from TALENT

The model and default hyperparameters come from the authors' [TALENT repository](https://github.com/LAMDA-Tabular/TALENT).

| Upstream file | SHA-256 of the retrieved source |
| --- | --- |
| `TALENT/model/models/modernNCA.py` | `02fce6a107998ab7212774507998e77535f630fbf4ee328acf8519ad7c10632f` |
| `TALENT/model/lib/tabr/utils.py` | `69bf308f1368d5fdfab53277c50387afe0b828cb7cc3fdc65866d215d229ada4` |
| `TALENT/configs/default/modernNCA.json` | `ea4dc58f92ea9c5d0be7e1c35b38d28d247b6d3c589da10e16c2dcd951a74700` |

`official_model.py` changes the embedding factory import to the local PLR-only adapter. `embeddings.py` contains the corresponding upstream layer definitions. The hashes above identify the retrieved upstream files before adaptation. See [LICENSE](LICENSE).

The actual candidate configurations used for this single-floor experiment are in [ilc_baselines.py](../../ilc_baselines.py). All four models use the same held-out trajectories and point exclusions.
