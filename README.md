# HastaLens: AI-Powered Bharatanatyam Hasta Recognizer

*Hasta* (hand gesture) + *lens* (seeing): a computer-vision lens on the hand gestures of Bharatanatyam.

HastaLens recognises the hand gestures (**hastas**, often called **mudras**) of Bharatanatyam from a photo. Upload a close-up of a hand or a full photo of a dancer, and the app:

1. finds the hands, including in full-stage photos;
2. names each hasta, with a confidence score and a plain-English explanation of why;
3. shows what the hasta means, how it is defined in the texts and what it is used to express (its *viniyoga*).

You can mark each answer right or wrong, pick the correct hasta and leave a comment. That feedback is saved so the models can be retrained on real photos later.

**Fully local and private.** All the AI runs on your own machine: hand detection (MediaPipe), the recognition models and the reasoning. Your photos, results and feedback are stored in the local `data/` folder and never leave your computer. There are no cloud APIs, accounts or tracking. The internet is only used by the optional one-time setup commands that download the training data (Kaggle) and test photos (Wikimedia Commons), and when you click an outside link.

**Adaptable to other dance forms.** The recogniser reads hand shapes, not anything specific to Bharatanatyam, so it can be retrained for other forms that use hand gestures, such as Kuchipudi, Odissi, Mohiniyattam, Kathakali or Kathak. See [Adapting HastaLens to other dance forms](#adapting-hastalens-to-other-dance-forms).

![A full-stage photo: both hands found and named (Hamsasya and Alapadma, both confirmed correct), with confidence, reasoning and uses](docs/screenshots/result.png)

## Who it is for

- **Students** learning the hastas, who want to check a hand shape against the definition, or look up what a hasta means and where it is used.
- **Teachers** preparing class material, or showing a student how their hand differs from the textbook shape.
- **Dancers and choreographers** reviewing performance photos.
- **Rasikas (audiences)** who want to follow the story a dancer tells with their hands.
- **Developers and researchers** working on gesture recognition for Indian classical dance. The detector and classifiers are pluggable, and the Models page compares seven of them.

It is a study aid, not a judge: the models make mistakes, especially on real-world photos (see [Known limitations](#known-limitations)). Hand shapes and spellings also vary between banis (styles), so your guru's version wins.

## Hastas: what they are and where they come from

In Bharatanatyam, the dancer tells stories through *abhinaya* (expression). The hands carry much of that meaning. A single hand shape can stand for a flag, a lotus, a bird, the moon or a god, depending on context. In pure dance (*nritta*) the same shapes are used for their beauty rather than their meaning.

The hastas are codified in two Sanskrit texts:

- **[Natya Shastra](https://en.wikipedia.org/wiki/Natya_Shastra)**, attributed to Bharata Muni (roughly 200 BCE to 200 CE). It is the foundational treatise on Indian drama and dance, and describes hand gestures among many other things.
- **[Abhinaya Darpana](https://en.wikipedia.org/wiki/Abhinaya_Darpana)** ("mirror of expression") by [Nandikeshvara](https://en.wikipedia.org/wiki/Nandikeshvara). It is the text Bharatanatyam students learn hastas from, and the one this app follows.

Abhinaya Darpana defines:

| Group | Count | What it is | Examples |
|---|---|---|---|
| **Asamyuta hastas** | 28 | Single-hand gestures | Pataka (flag), Tripataka, Ardhachandra (half moon), Mushti (fist), Alapadma (full-blown lotus) |
| **Samyuta hastas** | 24 (some lists give 23) | Double-hand gestures, mostly two asamyuta shapes combined | Anjali (salutation), Swastika (crossed), Shivalinga, Matsya (fish), Garuda (eagle) |

For every hasta the text gives a *lakshana* (how to form it, e.g. "when the thumb is bent and the other fingers are close together and stretched, it is Pataka") and a *viniyoga* (a verse listing what it can depict). Pataka's uses, for instance, include the start of a dance, clouds, forest, night, a river, a horse, blessing and taking an oath.

Abhinaya Darpana also groups combinations of these hands for particular subjects: **devata hastas** (gods), dashavatara hastas (the ten avatars of Vishnu), navagraha hastas (the nine planets), bandhava hastas (relationships) and others.

Traditional spellings are kept (e.g. Pathaka, Mrgasheersha), and the glossary also links each hasta to other spellings. The full list the app knows is on its **Glossary** page.

## What it covers now, and what's next

- **Asamyuta:** 26 of 28 are recognised by trained models. Tripataka and Sandamsha are in the glossary but have no training photos yet, and Sandamsha is a moving gesture.
- **Samyuta:** 21 of 24 are recognised by trained models. Dola, Utsanga and Avahittha are recognised experimentally by rules from the book definitions.

> **Coming soon: Devata hastas.** The hand gestures for deities from Abhinaya Darpana, such as Brahma, Vishnu, Shiva, Saraswati, Lakshmi and Ganesha, will be added to the glossary and the recogniser.

Later ideas: the other hasta groups (dashavatara, navagraha, bandhava), practice modules for students, and quizzes for self-evaluation.

## Using the app

1. **Recognize:** drag a photo onto the page, or click to choose one. JPEG, PNG, WebP and iPhone HEIC all work.
   - **Close-ups:** keep the whole hand in frame, in focus and well lit.
   - **Full-stage photos:** each hand should be at least 80 px tall.
2. **Read the result.** Each gesture found gets:
   - a card with its name, single/double-hand category, a confidence bar and the top 3 candidates;
   - the reasoning: which fingers are straight, bent or touching, the book definition, how close the runner-up was and whether the shape looks like the training photos;
   - its uses.

   Every hasta name is a link, so you can compare it with the alternatives.
3. **Give feedback:** mark the result *Right* or *Wrong*. If it's wrong, pick the correct hasta and say what was off.
4. **Rejected or unknown photos.** Photos that are blurry, too dark, too small, not images or show no hand are rejected, and the app says why. If a gesture doesn't match any of the 52 hastas, a popup says so.
5. **Glossary:** browse all 52 hastas, or filter by name, meaning or use (`/glossary/?q=moon`). Each hasta page shows its definition, shape, uses, reference photos and the photos already classified as it.
6. **Models:** compare the recognition models (accuracy, precision, recall, F1, speed, size), with pros and cons and links to read more.
7. **History:** every photo analysed. Filter it by status, hasta or model.

| | |
|---|---|
| ![Recognize page with drag-and-drop upload and recent results](docs/screenshots/recognize.png) | ![Model comparison page](docs/screenshots/models.png) |

<sub>The result screenshot uses a performance photo whose predictions were confirmed correct with the app's own feedback buttons. The Glossary is not shown because its reference photos come from a copyrighted course book.</sub>

### Look and feel

The app opens in a light theme. The header toggle switches to dark, and the choice is saved in the browser. The logo and favicon are a [Bharatanatyam dancer illustration](https://www.vecteezy.com/vector-art/73638836-indian-traditional-bharatanatyam-dancer-performing-in-beautiful-costume-with-jewelry) from [Vecteezy.com](https://www.vecteezy.com), and the site's colours (marigold, kumkum red, peacock teal, ivory) come from it. See [Credits](#credits-and-attribution).

### Deep links

Hasta names in reasoning text and book definitions link to their glossary pages, and so do the top-3 alternatives. Each use (viniyoga) links to a filtered glossary, e.g. `/glossary/?q=moon` lists every hasta used for the moon. Glossary sections have anchors (`/glossary/#samyuta`), and so do model rows (`/models/#landmark_svm`). History can be filtered in the URL: `/history/?mudra=pataka`, `?status=rejected` or `?classifier=landmark_mlp`. Outside links go to Wikipedia (Bharatanatyam, Abhinaya Darpana, Nandikeshvara, Natya Shastra, and each hasta's row on *List of mudras (dance)* where it is listed), MediaPipe, the Kaggle dataset, Commons sources and the Creative Commons licenses.

## Adapting HastaLens to other dance forms

Most of the pipeline doesn't depend on the dance form:
- **Hand detection:** MediaPipe Hand and Pose Landmarker.
- **Hand-shape features:** 229 numbers that don't change with position, rotation, size or left vs right hand.
- **Two-hand geometry:** touching, stacked, crossed or apart.
- **Shared parts:** the quality checks, feedback loop, glossary pages and model comparison.

Only the vocabulary and the training photos change. To support another form, for example Kathakali, whose 24 basic mudras come from *Hastalakshana Deepika*:

1. **Glossary:** list the gestures, their meanings, shapes and uses, and any two-hand combination rules, in `CURATION` in `scripts/compile_glossary.py`. Run it to write `data/glossary/mudras.json`, then run `manage.py build_glossary`.
2. **Training photos:** point `services/datasets.py` at a labelled dataset (one folder per gesture), and map its folder names to glossary slugs in `DATASET_CLASSES`. Kaggle already has Kathakali and Kathak mudra datasets to start from.
3. **Train and compare:** run `manage.py extract_landmarks`, `train_models` and `evaluate_models`. The Models page then shows which classifier works best for the new form.
4. **Collect real photos:** feedback from the app is saved as labelled crops, ready to be added to the next round of training.

Many hastas are shared across Indian classical forms (Pataka, Mushti and Alapadma, for example), so a single model covering several forms is also possible.

## Start / stop

```bash
# one-time setup (Python 3.12; the system python3 is 3.14 and mediapipe has no wheels for it)
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python manage.py migrate
.venv/bin/python manage.py build_glossary

# start
.venv/bin/python manage.py runserver 127.0.0.1:8000        # open http://127.0.0.1:8000

# stop (Ctrl-C in its terminal, or from anywhere)
lsof -ti tcp:8000 -sTCP:LISTEN | xargs kill
```

The first photo after a start takes a second or two longer, while MediaPipe and the model load.

> **Fresh clone:** `data/` is not in the repository. It holds the 1.4 GB dataset, the trained models, your uploads and the glossary, which is built from the course-book transcriptions. Download the dataset, train and fetch with the commands under [Rebuild data and models from scratch](#rebuild-data-and-models-from-scratch). The glossary step needs the book transcriptions in `data/glossary/sampada/text/`, which are not distributed for copyright reasons.

The settings come from environment variables, all optional:

| Variable | Default | Meaning |
|---|---|---|
| `DATA_DIR` | `./data` | Where all state lives (SQLite, uploads, model weights, datasets) |
| `MUDRA_CLASSIFIER` | `landmark_mlp` | Active classifier (see the Models page) |
| `MUDRA_DETECTOR` | `mediapipe_hands_pose` | Active hand detector |
| `DJANGO_SECRET_KEY`, `DJANGO_DEBUG`, `DJANGO_ALLOWED_HOSTS` | dev values | Set real values for any shared deployment |

Run the tests with `.venv/bin/python manage.py test mudras` (37 tests). They use an in-memory database and a temporary `DATA_DIR`, so they never touch your uploads.

## Rebuild data and models from scratch

```bash
.venv/bin/python scripts/compile_glossary.py        # book transcriptions -> data/glossary/mudras.json (+ a local mudras.md, not in the repo)
.venv/bin/python manage.py build_glossary           # mudras.json -> Mudra table
.venv/bin/python manage.py import_sources           # download (1.4 GB, no Kaggle login needed) + split the Kaggle dataset
.venv/bin/python manage.py fetch_commons_images     # captioned hasta photos from Wikimedia Commons (external test set)
.venv/bin/python manage.py extract_landmarks        # MediaPipe over ~32k photos (~2 min on 10 cores)
.venv/bin/python manage.py train_models             # 6 landmark classifiers (~5 min)
.venv/bin/python manage.py train_models --cnn-only  # MobileNetV3 fine-tune (~15 min on Apple MPS)
.venv/bin/python manage.py evaluate_models          # Models page numbers + data/eval/report.{json,md}
```

## Architecture

### System overview

The app is a single Django project (`hastalens`) with one app (`mudras`), following Model-View-Template. Recognition logic lives in a service layer, so views stay thin. Everything stateful lives under `DATA_DIR`, so code can be replaced on deploy without losing uploads, feedback or trained models.

```
 Browser (HTML templates + app.css + app.js, light/dark theme)          scripts / curl
        │  GET pages, POST multipart form                                     │  POST /api/...
        ▼                                                                     ▼
 ┌───────────────────────────── Django (hastalens/urls.py → mudras/urls.py) ─────────────────────────┐
 │  VIEWS (thin)        views/pages.py: recognize, result, feedback, glossary, mudra, models, history │
 │                      views/api.py:   recognize_api, decision_api (JSON)                            │
 │        │ calls                                                                                     │
 │        ▼                                                                                           │
 │  SERVICES            recognizer.py ─► quality.py ─► detection/ (registry) ─► classifiers/ (registry)│
 │  (all logic)                 │            routing.py · samyuta.py · features.py                    │
 │                      feedback.py · glossary.py · reports.py · serializers.py                       │
 │        │ ORM                                   │ files                                             │
 │        ▼                                       ▼                                                   │
 │  MODELS (models.py)          TEMPLATES (templates/mudras/*.html) render the context from views     │
 └────────┼───────────────────────────────────────┼───────────────────────────────────────────────────┘
          ▼                                       ▼
   data/db/mudra.sqlite3 (WAL)          data/uploads, crops, annotated, glossary, models, sources
   metadata: Mudra, ModelVersion,       blobs: photos, crops, reference images, MediaPipe .task files,
   Upload, Recognition, Prediction,     classifier weights (joblib / .pt), datasets, eval reports
   Decision, LabeledImage
```

| Layer | Responsibility | Rule |
|---|---|---|
| **Model** (`models.py`) | Metadata tables. Blobs are referenced by paths relative to `DATA_DIR`. | No business logic |
| **View** (`views/`) | Parse the request, call a service, pick a template or JSON, map errors to status codes | Never touch MediaPipe, sklearn or files directly |
| **Template** (`templates/mudras/`) | Render pages. `app.js` only adds drag-and-drop, the theme toggle and feedback-form toggling. | No build step, no framework |
| **Service** (`services/`) | Everything else: checks, detection, classification, reasoning, feedback, reports, training | Never imports `django.http` |

### URL map

| URL | View | What it does |
|---|---|---|
| `/` | `pages.recognize_page` | Upload form (GET); runs recognition and redirects to the result (POST) |
| `/result/<id>/` | `pages.result_page` | Annotated photo, gestures, confidence, top-3, reasoning, uses, feedback forms, out-of-vocabulary popup |
| `/prediction/<id>/feedback/` | `pages.feedback` | Saves a right/wrong decision, correction and comment (POST) |
| `/glossary/`, `/glossary/<slug>/` | `pages.glossary_page`, `pages.mudra_page` | All hastas; one hasta with its definition, uses and classified photos |
| `/models/` | `pages.models_page` | Model comparison, pros/cons, read-more links |
| `/history/` | `pages.history_page` | Every recognition |
| `/api/recognize` | `api.recognize_api` | Multipart `image` (+ optional `detector`, `classifier`) → JSON result (422 if rejected) |
| `/api/predictions/<id>/decision` | `api.decision_api` | `verdict=correct/incorrect`, `corrected`, `comment` → JSON |
| `/media/...` | `django.views.static.serve` | Images under `DATA_DIR` (uploads, crops, annotated, glossary, sources, features only) |
| `/admin/` | Django admin | Browse all metadata tables |

### Request lifecycle (upload → result)

1. `POST /` with the photo. `recognize_page` passes the bytes to `recognizer.recognize()`.
2. `recognize()` stores the upload once per SHA-256 (`data/uploads/YYYY/MM/<sha>.jpg`, upright JPEG) and runs `analyse()`, which has no side effects:

```
photo ─► quality.decode/check ──reject──► reasons
            │ upright RGB
            ▼
      detection: MediaPipe Hand Landmarker (whole photo; black-border retry for close-ups)
                 + Pose Landmarker -> enlarged crops around each wrist for full-body dance photos
            │ hands (21 landmarks each, pixel + 3D "world" coordinates)
            ▼
      routing: are two hands touching, stacked or crossed?  ── yes ─► pair model (samyuta)
            │ no                                                     + glossary rules for hastas with no photos
            ▼
      single-hand model (all classes: a samyuta photo where only one hand is visible can still be named)
            │
            ▼
      out-of-vocabulary check: confidence < 0.45, or shape far from every training class centroid,
                               or hand < 80 px  ─► "not a recognised hasta" popup / "too small"
            │
            ▼
      reasoning (finger states, book definition, runner-up margin, two-hand relation),
      crops + annotated image, Recognition/Prediction rows
```

3. `recognize()` saves a crop per gesture and an annotated image, then writes one `Recognition` row and one `Prediction` row per gesture, all in one transaction.
4. The browser is redirected to `/result/<id>/`. The feedback form posts a `Decision`. A decision with a label also writes a `LabeledImage(source="user_feedback")` row, which records the crop, the corrected hasta and the model version, ready for retraining.

### Offline data and training pipeline

These are management commands that run separately from the web server. Their outputs land in `DATA_DIR`, and the server picks them up on the next start.

```
 tmp/mudra_glossary/*.HEIC ─sips + vision transcription─► data/glossary/sampada/{pages,text}
                                         │
          scripts/compile_glossary.py ◄──┘  (+ curated meanings, dataset class map, samyuta rules)
                     │
                     ├─► data/glossary/mudras.json + refs/*.jpg + mudras.md ──build_glossary──► Mudra table
                     │
 Kaggle (public API) ─import_sources─► data/sources/kaggle/…/index.csv (80/10/10 split by photo run) ─► LabeledImage
 Wikimedia Commons API ─fetch_commons_images─► data/sources/wikimedia/ + attribution.json ─────────────► LabeledImage
                     │
                     ▼
            extract_landmarks (MediaPipe, process pool) ─► data/features/kaggle_landmarks.npz + hand crops
                     │
                     ▼
            train_models ─► data/models/<name>/{model.joblib | model.pt, meta.json} ─► ModelVersion
                     │
                     ▼
            evaluate_models (test split + book + Commons photos through analyse()) ─► data/eval/report.{json,md}
                                                                                    └► Models page
```

### Deployment and persistence boundary

- **Code** (replaceable on every deploy): `hastalens/`, `mudras/`, `scripts/`, `requirements.txt`.
- **State** (never rebuilt): `DATA_DIR` (default `./data`; point it at a mounted volume in production). Migrations are additive. Uploads are content-addressed, so re-uploading the same photo reuses the stored file. Model versions are recorded in `ModelVersion`, so every past prediction keeps a link to the model that made it.
- SQLite runs in WAL mode, so a notebook or BI tool can read while the server writes. Behind a real web server, serve `/media/` and `/static/` from there and run Django under gunicorn or uwsgi.

### Naming in the code

The Django project package is `hastalens` (settings, URLs). The app package is `mudras`, named after the domain (hastas are commonly called mudras), and its database tables use that name.

### Plug-in models and features

**Plug and play.** A detector is a class with `detect(rgb) -> Detection`. A classifier is a class with `predict_single(hands, rgb)` and `predict_pair(a, b, rgb)`. Add one to the `REGISTRY` in `services/detection/` or `services/classifiers/`. Then select it with `MUDRA_DETECTOR` / `MUDRA_CLASSIFIER`, or per request (`POST /api/recognize` with `classifier=landmark_svm`).

**Landmark features.** These are 210 pairwise distances, 15 joint bend angles and 4 finger-spread angles, computed from MediaPipe's 3D world landmarks. They don't change when the hand moves, rotates or scales, or between left and right hands. Two-hand gestures use both hands' features plus 14 placement numbers: relative wrist and centre offsets, box overlap, hand directions, whether the forearms cross, and fingertip and wrist distances.

## App structure

```
hastalens/                  Django project: settings (DATA_DIR, SQLite in WAL mode, MUDRA pipeline settings), urls
mudras/                     the app
  models.py                 Mudra, ModelVersion, Upload, Recognition, Prediction, Decision, LabeledImage
  views/pages.py            HTML pages (thin: parse request -> call service -> render)
  views/api.py              JSON: POST /api/recognize, POST /api/predictions/<id>/decision
  services/
    quality.py              decode (HEIC, EXIF rotation) + input checks with user-facing reasons
    detection/              hand detectors (plug-in registry): mediapipe_hands, mediapipe_hands_pose
    classifiers/            classifiers (plug-in registry): 6 landmark models + cnn_mobilenetv3
    features.py             229 hand-shape features + plain-English finger description for the reasoning
    samyuta.py              two-hand geometry (touching/stacked/crossed/apart), pair features, glossary rules
    routing.py              when two hands count as one double-hand gesture (shared by app and evaluation)
    recognizer.py           the pipeline: analyse() (no side effects) and recognize() (saves everything)
    feedback.py             right/wrong decisions -> Decision + LabeledImage(user_feedback)
    glossary.py, reports.py, serializers.py
    datasets.py, extraction.py, training.py, cnn_training.py, crop_dataset.py   training pipeline
  management/commands/      build_glossary, import_sources, fetch_commons_images, extract_landmarks,
                            train_models, evaluate_models
  templates/mudras/         base, recognize, result, glossary, mudra, models, history
  static/mudras/            app.css (light default + dark theme, palette from the logo), app.js (drag and drop)
  static/mudras/brand/      logo + favicons (Vecteezy illustration), CREDITS.md, Vecteezy license PDF
  templatetags/mudra_links.py  filters that turn hasta names, licenses and detectors into links
  tests/                    quality checks, two-hand geometry, pages, pipeline, feedback
scripts/compile_glossary.py merges the book transcriptions + curated meanings -> mudras.json, mudras.md
scripts/make_brand_icons.py builds the logo and favicons from the Vecteezy illustration
mudras.md                   local directory of all hastas, generated (git-ignored: quotes the copyrighted book)
docs/screenshots/           README screenshots
data/                       ALL state (never deleted by deploys; back it up)
  db/mudra.sqlite3          metadata (see below)
  uploads/YYYY/MM/<sha256>.jpg   user photos, stored once per content hash (upright JPEG)
  crops/, annotated/        per-gesture crops and annotated result images
  glossary/                 mudras.json; sampada/pages (book page photos), sampada/text (transcriptions), sampada/refs (cropped reference photos)
  sources/kaggle/...        Kaggle dataset (hard links, plus index.csv with the train/val/test split)
  sources/wikimedia/        Commons photos + attribution.json
  features/                 extracted landmarks (npz) + hand crops for CNN training
  models/<name>/            weights + meta.json (metrics) per classifier; models/mediapipe/*.task
  eval/report.{json,md}     model comparison
```

### Storage

Image blobs live on disk under `data/`. Metadata lives in SQLite at `data/db/mudra.sqlite3`. Rows store paths relative to `DATA_DIR`, so the whole folder can be moved or mounted elsewhere.

| Table | What it stores |
|---|---|
| `Mudra` | Glossary: 52 hastas, with definition, uses, components (samyuta), reference image and sources |
| `ModelVersion` | Every trained classifier: detector, classes, weights path, the data it was trained on, full metrics, whether it's active |
| `Upload` | Each distinct photo (sha256, path, size) |
| `Recognition` | One pipeline run: status (ok / rejected / unknown), reject reasons, quality measures, detector, classifier, model version, timing, full result |
| `Prediction` | Each gesture found: kind, label, confidence, top-3, hand boxes, crop, reasoning, in-vocabulary flag |
| `Decision` | User feedback: right/wrong, corrected hasta, comment (history kept) |
| `LabeledImage` | Every labelled image and where it came from: Kaggle (with split), book references, Wikimedia Commons, user feedback (with the model version that made the prediction and the decision that labelled it) |

## Data sources

| Source | What it gives | License |
|---|---|---|
| Kaggle [krithi9977/bharatanatyam-mudra-dataset-balanced](https://www.kaggle.com/datasets/krithi9977/bharatanatyam-mudra-dataset-balanced) | 9,311 photos (37,300 files with edited copies) of 49 classes: 26 asamyuta hastas (Katakamukha in 3 variants) and 21 samyuta hastas. Green-screen studio shots. | CC BY-NC-SA 4.0 |
| SAMPADA course book (Potti Sreeramulu Telugu University), photographed pages in `tmp/mudra_glossary/` | Definitions, uses (viniyoga) and a reference photo for all 28 asamyuta and 24 samyuta hastas. Transcribed to `data/glossary/sampada/text/`. | Copyrighted; used as a personal reference |
| Abhinaya Darpana (Nandikeshvara) | Short meanings and plain-English shapes (condensed) | Public domain text |
| [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Mudras_in_Indian_classical_dance) (free API) | 21 captioned hasta photos (external test set) and 4 dance-performance photos | CC BY-SA, see `data/sources/wikimedia/attribution.json` |

**Splits.** Neighbouring photo numbers in the Kaggle dataset are near-identical shots, and its own train/val split leaks edited copies. So the data is re-split 80/10/10 by contiguous runs of photo numbers, and edited copies are used for training only. Test numbers below are from photos the models never saw.

**Not covered.** Tripataka and Sandamsha (an asamyuta hasta that is a moving gesture) have no training photos. Dola, Utsanga and Avahittha (samyuta hastas) have none either. Those three are recognised by rules from the book definitions: both hands' shapes, how they are placed, and where the body pose puts them (thighs, shoulders or chest). They are marked *experimental*.

## Model comparison

Run `manage.py evaluate_models` to regenerate this (it also writes `data/eval/report.md`). The same numbers are on the in-app **Models** page, with links to read more about each model.

- **System** scores the held-out Kaggle test split (921 photos never used in training), routed exactly like the app routes photos. A missed hand counts as wrong. Precision, recall and F1 are macro averages over the 49 classes.
- **Single-hand F1** is the asamyuta classes and **Double-hand F1** the samyuta classes.
- **Book** and **Commons** run the full app on photos from other sources: the course book's reference photos and captioned Wikimedia Commons photos. Only hastas the models were trained on are included.

| Model | System acc | Precision | Recall | F1 | Top-3 | Single-hand F1 | Double-hand F1 | Book | Commons | ms/hand | MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn_mobilenetv3 | 0.991 | 0.984 | 0.984 | 0.982 | 1.000 | 0.982 | 0.983 | 16/48 | 10/20 | 45.12 | 17.25 |
| landmark_mlp | 0.920 | 0.866 | 0.866 | 0.853 | 0.959 | 0.854 | 0.811 | 20/48 | 9/20 | 0.001 | 2.29 |
| landmark_svm | 0.921 | 0.882 | 0.847 | 0.847 | 0.970 | 0.847 | 0.819 | 19/48 | 11/20 | 1.179 | 19.28 |
| landmark_rf | 0.892 | 0.879 | 0.782 | 0.804 | 0.947 | 0.783 | 0.818 | 16/48 | 10/20 | 0.244 | 163.52 |
| landmark_gbm | 0.890 | 0.864 | 0.763 | 0.785 | 0.947 | 0.786 | 0.779 | 17/48 | 10/20 | 0.145 | 6.16 |
| landmark_knn | 0.882 | 0.779 | 0.810 | 0.771 | 0.921 | 0.772 | 0.801 | 17/48 | 6/20 | 0.151 | 119.58 |
| landmark_logreg | 0.860 | 0.749 | 0.811 | 0.768 | 0.941 | 0.742 | 0.853 | 18/48 | 13/20 | 0.001 | 0.18 |

**Recommendation:** keep `landmark_mlp` as the default. It is close to the best landmark model on the test split, scores best on the book photos, and is 2 MB and sub-millisecond. The CNN wins the test split by a wide margin (99%), but it learned the dataset's green-screen studio look, so on real photos it is no better than the landmark models. All models drop to roughly 30–65% on the book and Commons photos. With only 48 and 20 photos, differences of 2–3 photos between models are noise. More varied training photos are the next real step, such as user feedback crops or other datasets.

### Pros and cons

**cnn_mobilenetv3**

- + By far the best on the test split (99% accuracy)
- + Sees pixels, so it uses both hands, hidden fingers and skin folds at once
- − Learns the dataset's green-screen look: no better than the landmark models on real photos (book, Commons)
- − Needs PyTorch (~1 GB) and a GPU/Apple MPS to train; 17 MB

**landmark_mlp**

- + Best balance: near-top accuracy on the test split and the best score on the course-book photos
- + Tiny (2 MB) and fast (well under 1 ms per hand)
- − Over-confident on unfamiliar photos (wrong answers at 95%+)
- − Depends on MediaPipe placing every landmark correctly

**landmark_svm**

- + Highest test accuracy and precision among the landmark models
- + Good margins between look-alike shapes
- − Slowest landmark model to train and run (probability calibration)
- − 19 MB

**landmark_rf**

- + Robust, little tuning
- + High precision
- − Largest file (160+ MB)
- − Lower recall on rare classes

**landmark_gbm**

- + Strong on tabular features, handles feature interactions
- + Small file
- − Slow to train with ~50 classes
- − Lower recall on rare classes

**landmark_knn**

- + No real training: new labelled photos (e.g. user feedback) count straight away
- + Easy to explain: 'looks like these training hands'
- − Weakest on photos from outside the dataset
- − Stores every training hand (120 MB)

**landmark_logreg**

- + Simplest and most explainable (one weight per feature)
- + Generalises best to the Wikimedia photos: a simple model overfits the studio data less
- − Lowest accuracy on the test split
- − Linear: misses subtle finger differences


## Known limitations

- **Real photos score lower than the test set.** Every training photo is a green-screen studio shot. On the book's reference photos and the Wikimedia Commons photos, which are small, shot at angles and lit differently, accuracy drops a lot (see the table). Your feedback is saved as labelled crops (`LabeledImage`, source `user_feedback`) so it can be added to training.
- **Wrong answers can still be confident.** The out-of-vocabulary check catches low confidence and unusual hand shapes, but it misses many confident wrong answers on unfamiliar photos.
- **Overlapping hands.** MediaPipe often finds only one hand when the hands overlap (true for about half of the dataset's samyuta photos). The single-hand model then names the samyuta from the visible hand, or gets it wrong.
- **Small hands.** Hands under about 80 px (common in full-stage photos) are flagged as too small, and their labels are only a best guess.

## Credits and attribution

| What | Source | License / terms |
|---|---|---|
| Logo, favicons, site colour palette | ["Indian traditional Bharatanatyam dancer performing in beautiful costume with jewelry"](https://www.vecteezy.com/vector-art/73638836-indian-traditional-bharatanatyam-dancer-performing-in-beautiful-costume-with-jewelry) (asset 73638836) from [Vecteezy.com](https://www.vecteezy.com) | Vecteezy Free License: credit "Vecteezy.com" with a link (done in the site footer and here). See `mudras/static/mudras/brand/CREDITS.md` and the license PDF next to it. |
| Training photos | [krithi9977/bharatanatyam-mudra-dataset-balanced](https://www.kaggle.com/datasets/krithi9977/bharatanatyam-mudra-dataset-balanced) on Kaggle | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| External test photos | [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Mudras_in_Indian_classical_dance) contributors (Aruna at ml.wikipedia, Arpitha05, Wanterlust678, Augustus Binu, Natyacharya Mithun Shyam, Spd2002) | CC BY-SA 3.0 / 4.0, per file in `data/sources/wikimedia/attribution.json` |
| Hasta definitions, uses, reference photos | SAMPADA Bharatanatyam course book (Potti Sreeramulu Telugu University) | Copyrighted; used as a personal study reference |
| Hand and pose detection models | [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) Hand Landmarker and Pose Landmarker | Apache 2.0 |
| CNN backbone | [MobileNetV3](https://arxiv.org/abs/1905.02244) ImageNet weights via torchvision | BSD-3-Clause (torchvision) |


## License

The code is released under the [MIT License](LICENSE). Third-party content keeps its own terms, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md):
- **Logo:** Vecteezy Free License, which requires credit.
- **Screenshot photo:** not licensed for reuse.
- **Kaggle training data:** CC BY-NC-SA 4.0. Any model trained on it can only be shared non-commercially, under the same terms.
