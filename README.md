# CurbSight

**AI-assisted curbside bin inspections for cleaner recycling and compost.**

An inspector photographs an open bin with a phone. CurbSight finds the contaminants (plastic bags, food in the recycling, batteries and more), judges them against *that city's* own rules, and produces a personalized notice for the resident plus the route-review records California cities must keep under SB 1383. No hardware is needed beyond a phone.

> Built for **Arbiter Hacks V1, Theme track: Rethinking Waste**. Work in progress.

## Status

| Part | State |
|---|---|
| City rules engine (YAML) | ✅ San Francisco and Boise, from their official guides |
| Photo ingestion (rotation fix, metadata stripping) | ✅ first version |
| Detection dataset | 🔄 public data converted and merged (TACO, Bower, Mendeley synthetic); own photos being shot |
| Detector + vision-language model pipeline | ⏳ |
| Inspector app, notices, dashboard | ⏳ |

## Repository layout

```
app/      the product: rules engine, pipeline, web app
ml/       data preparation, training and evaluation
rules/    one YAML file per city (what goes in which bin)
tests/    automated tests (pytest)
```

## Data

Own photos are taken by the team following [docs/data-collection.md](docs/data-collection.md); the test set uses only these, split by scene so near-identical shots never sit on both sides.

Public datasets are mapped onto our 9 classes by [ml/class_map.yaml](ml/class_map.yaml) (every source category is assigned explicitly: one of our classes, background, or "skip the image"):

```powershell
python -m ml.get_taco    # TACO: downloads ~500 images + writes YOLO labels
python -m ml.get_bower   # Bower: converts the downloaded .parquet file (see the script's header)
python -m ml.get_mendeley --zip <path to the downloaded zip>   # synthetic set: rope, cloth, glass
python -m ml.build_dataset --zip   # merge everything into one YOLO dataset + a zip for training
```

Training runs on a free Kaggle GPU with [ml/train_kaggle.ipynb](ml/train_kaggle.ipynb) (upload the zip as a private Kaggle dataset, then run all cells).

## Run the tests

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```

## Credits

Public datasets used for training (each image's source and license is listed in the `sources.csv` written next to it):

| Dataset | License | Used for |
|---|---|---|
| [TACO: Trash Annotations in Context](https://github.com/pedropro/TACO) (Proença & Simões, 2020, [arXiv:2003.06975](https://arxiv.org/abs/2003.06975); data on [Zenodo](https://zenodo.org/records/3587843)) | CC BY 4.0 | plastic film, glass, foam, rope, tissues, food, shoes |
| [Bower waste annotations](https://huggingface.co/datasets/BowerApp/bower-waste-annotations) (BowerApp) | MIT | batteries and electronics, plastic film, glass |
| [A synthetic outdoor waste image dataset with YOLO-format annotations](https://data.mendeley.com/datasets/2x69gjbcz6/2) (Siam & Deb, Mendeley Data V2, 2026, [doi:10.17632/2x69gjbcz6.2](https://doi.org/10.17632/2x69gjbcz6.2)) | CC BY 4.0 | rope and string, clothing, glass |

City rules are summarized from the official guides of [Recology San Francisco](https://www.recology.com/recology-san-francisco/what-goes-where/), [SF Environment](https://www.sfenvironment.org/sfrecycles) and the [City of Boise Curb It program](https://www.cityofboise.org/departments/public-works/curb-it/); each rule file lists its sources and retrieval date, and marks the few rules the guides don't cover.

Class mappings were changed from the originals (our 9 classes instead of theirs); see [ml/class_map.yaml](ml/class_map.yaml).

## License

MIT. See [LICENSE](LICENSE).
