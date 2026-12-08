# Face the Look

Makeup tutorial recommender. Describe a look, get three tutorials.

- **Demo:** open `Face the Look demo.html` in Chrome. Nothing to install, works offline.
- **Evaluation:** `pip install numpy`, then `python face_the_look.py`

| File | What it is |
|---|---|
| looks.csv | The 48 looks and their tags |
| face_the_look.py | Cleaning, search, personalizing, evaluation |
| vectors.json | Word vectors taken from spaCy en_core_web_md |
| results.json | Output of the last run |

The demo uses the same ranking as the Python code, rewritten in JavaScript.
Face detection: @vladmandic/face-api (tiny detector, 68 landmarks).

Built with help from Claude (code, tags and test searches).
