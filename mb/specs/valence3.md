# SPEC — mb/valence3.py  (student task VALENCE3)

Write ONE Python 3 file `mb/valence3.py`. It is an offline few-shot benchmark for a fruit-fly
mushroom-body valence circuit on THREE object classes: pizza (+1, approach), orange (-1, avoid),
cheese (0, neutral → sit). Build ON the context file `mb/cheese.py`: import from it
(`sys.path.insert(0, HERE); from cheese import pn_features, MushroomBody`), do not copy it.

Requirements
1. Images: `mb/data/<class>/*.{jpg,jpeg,png,webp,heic}` (case-insensitive) for class in pizza, orange, cheese.
   Load with PIL, convert RGB, resize 64x64, float32 /255. For HEIC try `pillow_heif.register_heif_opener()`
   inside try/except ImportError. If a class folder has <3 images, generate 200 synthetic ones:
   pizza = brown/red disc with yellow cheese blobs and dark red pepperoni circles; orange and cheese =
   call `cheese.synth("orange"|"cheese", rng)`.
2. Features: `F = pn_features(X)` once for the whole set.
3. For shots in (1,3,5) and seeds 0..9: pick `shots` training images per class, rest is test.
   Model "fly": MushroomBody(64, rng). learn(f, +1) for pizza, learn(f, -1) for orange, NOTHING for cheese.
   Predict with drive d: d > +t → pizza, d < -t → orange, else cheese, with t = 0.25 * median(|d|) over the test set.
   Report 3-class accuracy, and also "approach/avoid accuracy" on pizza+orange test images only (sign of d).
   Baseline "logreg": sklearn LogisticRegression(max_iter=500) on F with all 3 classes.
4. Output: print a table; write `mb/out/valence3.json` {"sources":{class:"N real"|"N synthetic"},
   "table":{model:{shots:[mean,std]}}, "approach_avoid":{shots:[mean,std]}}.
5. CLI: argparse `--seeds` (default 10), `--out` (default mb/out). Under 150 lines. No network. numpy, PIL, sklearn only.
