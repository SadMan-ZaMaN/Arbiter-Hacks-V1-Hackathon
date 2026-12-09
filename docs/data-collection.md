# Data collection protocol

How CurbSight's own photos were taken. Public datasets (credited in the README) provide most of the training data. These ~100 photos provide **the entire test set**, the classes that public data rarely shows inside bins, and the demo footage.

## Design

- **25 scenes × 4 shots = 100 photos.** A *scene* is one arrangement of items in one bin. All 4 shots of a scene always go into the same data split, so near-identical photos can never leak from training into testing.
- **Three bin roles:** recycling (15 scenes), organics (6), trash (4). The folder a photo is saved in records its role. Two or three different physical containers are used so the model doesn't learn one bin's color.
- **Containers:** anything with walls that the camera looks down into: a cardboard box, bucket, laundry basket, storage box or dustbin, with the rim in frame. **No bin liner inside and no plastic sheet underneath:** a liner is `plastic_film`, and as unlabeled background it would teach the model to ignore plastic, including black bags of recyclables (`bagged_material`). Shooting at home is fine; the daylight batch goes on a balcony, roof or doorstep, or beside a large open window.
- **Every one of the 9 classes appears in at least 5 scenes (≥ 20 photos).** `hazardous` and `glass` appear in 7.
- **3 clean scenes** (nothing to label) teach the model what an acceptable bin looks like and reduce false alarms.
- **Three lighting batches:** daylight, afternoon shade or window light, and evening room light with flash.
- **Labels describe the item, not the verdict.** Food scraps are labeled `food_waste` even in the organics bin, where they're allowed. The city rules decide what's wrong.

## Shot recipe (every scene)

| Shot | How |
|---|---|
| Top-down | Phone about 1 m above the opening; whole opening in frame |
| Inspector angle | About 45° from the front, as if the lid was just lifted |
| Close | About 40 cm away, contaminants fill about half the frame; no digital zoom |
| Other side | Walk to the opposite side or turn the bin 90° (with flash in the evening batch) |

Between scenes: swap items, reshuffle the base layer, move contaminants (on top, half-buried, at the edge), and vary how full the bin is.

## Scenes

**Base layer:** the ordinary items that fill a bin the way a household would, with the scene's contaminants mixed in. Every photo shows the whole filled bin, never one item on its own. Base layers are unlabeled background, so **nothing in a base layer may belong to one of the 9 classes**:
- **Recycling:** clean cans, plastic bottles, cardboard, paper, cartons (no glass)
- **Organics:** leaves, grass, twigs. Food scraps go on top in 1–2 piles, and each pile is labeled `food_waste`.
- **Trash:** items outside our classes, such as plastic cutlery, straws, sponges, gloves, sweepings (no bags, napkins or food)

| # | Light | Bin | Contaminants staged on top of the base layer |
|---|---|---|---|
| 1 | Daylight | Recycling | plastic_film (loose grocery bag), food_waste (banana peel) |
| 2 | Daylight | Recycling | glass (jar), bagged_material (tied bag of cans) |
| 3 | Daylight | Recycling | hazardous (2 dead AA batteries), foam (cup) |
| 4 | Daylight | Recycling | tangler (hose or rope coil), soiled_paper (greasy pizza box) |
| 5 | Daylight | Recycling | textile (T-shirt), plastic_film (cling wrap), glass (bottle) |
| 6 | Daylight | Recycling | none: clean bin |
| 7 | Daylight | Organics | soiled_paper (napkins), plastic_film (produce bag) |
| 8 | Daylight | Organics | glass (jar), foam (tray) |
| 9 | Daylight | Trash | hazardous (old phone or charger), food_waste |
| 10 | Afternoon | Recycling | hazardous (remote or power bank), bagged_material |
| 11 | Afternoon | Recycling | tangler (extension cord or string lights), food_waste |
| 12 | Afternoon | Recycling | soiled_paper (paper plate with food), foam (packing foam), textile (socks) |
| 13 | Afternoon | Recycling | plastic_film (2 chip bags), glass, hazardous (half-buried battery) |
| 14 | Afternoon | Recycling | bagged_material only, in a nearly empty bin (small in frame) |
| 15 | Afternoon | Organics | bagged_material (food tied in a plastic bag), tangler (twine) |
| 16 | Afternoon | Trash | glass (bottle), food_waste, soiled_paper |
| 17 | Afternoon | Recycling | none: clean bin |
| 18 | Evening | Recycling | overflowing bin: plastic_film, textile, hazardous |
| 19 | Evening | Recycling | tangler (cord), glass, soiled_paper |
| 20 | Evening | Recycling | foam, bagged_material, food_waste |
| 21 | Evening | Organics | plastic_film, hazardous (battery) |
| 22 | Evening | Organics | textile (sock or shoe), foam |
| 23 | Evening | Trash | hazardous (batteries), tangler, textile |
| 24 | Evening | Trash | glass, soiled_paper |
| 25 | Evening | Organics | none: yard waste only (leaves, twigs, grass) |

Food scraps in organics scenes (7, 8, 15, 21, 22) are also labeled `food_waste`.

## Privacy and safety
- No faces, house numbers, license plates, or mail and receipts showing names or addresses in frame.
- All metadata (including GPS) is stripped by `ml/ingest_photos.py` before labeling.
- Only dead batteries, never damaged, swollen, crushed or punctured ones. Gloves on; hands washed after food scraps.

## Processing
1. Photos are copied straight from the phone (chat apps strip the capture time) into `ml/data/raw/{recycling,organics,trash}/`. Best: one folder per scene inside the bin folder, e.g. `ml/data/raw/recycling/s01/` with that scene's 4 photos (the slate photos make this easy). Scene folders are used as-is; without them, scenes are rebuilt from the phone model and capture-time gaps.
2. `python -m ml.ingest_photos` turns the pixels upright, removes metadata, resizes to 1600 px, skips duplicates and writes `manifest.csv` with capture times.
3. After labeling, `python -m ml.split` groups photos into scenes and assigns whole scenes to train, validation or test. The test set gets every class at least twice and is locked once written.
