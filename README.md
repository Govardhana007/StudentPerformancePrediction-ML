# 🎓 Student Performance Prediction using Machine Learning

A machine learning project that predicts a student's academic performance level (**Low / Medium / High**) from classroom activity and attendance data. It trains and compares five classifiers, and can be run in two ways: a terminal script with data visualizations, and a Flask web app.

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Installation](#-installation)
- [Two Ways to Run the Project](#-two-ways-to-run-the-project)
  - [Method 1: Project.py (terminal, graphs and model comparison)](#method-1--projectpy-terminal--graphs--model-comparison)
  - [Method 2: app.py (Flask web app)](#method-2--apppy-flask-web-app)
- [Modular ML Pipeline (src/)](#-modular-ml-pipeline-src)
- [Machine Learning Workflow](#-machine-learning-workflow)
- [Results](#-results)
- [Known Limitations](#-known-limitations)
- [Future Improvements](#-future-improvements)

---

## 📖 Overview

The goal is to find which factors affect student marks and to predict the performance class of a student. The project covers:

- Exploratory data analysis (correlation heatmap and class-wise count plots)
- Data cleaning, encoding and validation
- Stratified 70/30 train-test split
- Training and evaluating **5 classifiers**
- Saving the trained models with `joblib`
- Predicting from the command line or a web form

**Target classes:**

| Label | Meaning | Encoded value (`src/` pipeline) |
|-------|---------|----------------------------------|
| `L` | Low performance | 0 |
| `M` | Medium performance | 1 |
| `H` | High performance | 2 |

---

## 📊 Dataset

**File:** `dataset/AI-Data.csv`: 480 student records, 17 columns, no missing values, 2 duplicate rows.

| Column | Description |
|--------|-------------|
| `gender` | Student gender (M/F) |
| `NationalITy` | Student nationality |
| `PlaceofBirth` | Place of birth |
| `StageID` | Education level (lowerlevel / MiddleSchool / HighSchool) |
| `GradeID` | Grade (G-02 to G-12) |
| `SectionID` | Class section (A/B/C) |
| `Topic` | Course topic |
| `Semester` | Semester (F / S) |
| `Relation` | Parent responsible for the student (Father / Mum) |
| `raisedhands` | Times the student raised a hand in class (0–100) |
| `VisITedResources` | Times the student visited course resources (0–99) |
| `AnnouncementsView` | Announcements viewed |
| `Discussion` | Participation in discussion groups (1–99) |
| `ParentAnsweringSurvey` | Parent answered the survey (Yes/No) |
| `ParentschoolSatisfaction` | Parent satisfaction with school (Good/Bad) |
| `StudentAbsenceDays` | Absence category (`Under-7` / `Above-7`) |
| **`Class`** | **Target: L / M / H** |

**Class distribution:** M = 211, H = 142, L = 127

**Features used for model training (4):**
`raisedhands`, `VisITedResources`, `Discussion`, `StudentAbsenceDays`

---

## 📁 Project Structure

```
StudentPerformancePrediction-ML/
│
├── app.py                  # Flask web app (uses the MLP model)
├── Project.py              # Terminal tool: graphs + 5-model training + manual test
├── requirements.txt        # Python dependencies
├── README.md
│
├── dataset/
│   └── AI-Data.csv         # Student dataset (480 rows)
│
├── src/                    # Modular ML pipeline
│   ├── inspect_data.py     # Dataset inspection (shape, nulls, duplicates, stats)
│   ├── preprocessing.py    # Cleaning, feature selection, encoding, validation
│   ├── split_data.py       # Stratified 70/30 train-test split
│   ├── train_models.py     # Train, evaluate, compare and save 5 models
│   └── predict.py          # Command-line prediction using saved MLP model
│
├── models/                 # Saved trained models (.pkl)
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   ├── perceptron.pkl
│   ├── logistic_regression.pkl
│   └── mlp_neural_network.pkl
│
├── templates/
│   └── index.html          # Web form UI
├── static/css/
│   └── style.css           # Web UI styling
└── reports/                # (empty) reserved for generated reports
```

---

## 🛠 Tech Stack

- **Language:** Python 3.12
- **Data:** pandas, numpy
- **ML:** scikit-learn (Decision Tree, Random Forest, Perceptron, Logistic Regression, MLP)
- **Visualization:** matplotlib, seaborn
- **Model persistence:** joblib
- **Web:** Flask, HTML, CSS

---

## ⚙️ Installation

**1. Clone or download the project and open it in VS Code**
```bash
git clone https://github.com/<your-username>/StudentPerformancePrediction-ML.git
cd StudentPerformancePrediction-ML
```

**2. Create and activate a virtual environment**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

> ⚠️ **Important for `Project.py`:** it only works with **pandas < 3**. If you hit
> `ValueError: could not convert string to float`, run:
> `pip install "pandas<3"`
> (The `src/` pipeline and `app.py` work with any pandas version.)

---

## 🚀 Two Ways to Run the Project

### Method 1 — `Project.py` (terminal + graphs + model comparison)

This is the all-in-one script. It loads the dataset, shows visualizations, trains five models and lets you test a custom student.

> ⚠️ `Project.py` reads `AI-Data.csv` from the **current working directory**, so run it from inside the `dataset` folder:

```bash
cd dataset
python ../Project.py
```

**What happens when you run it:**

1. A **Correlation Heatmap** of the numeric columns is displayed (close the window to continue).
2. An interactive **graph menu** appears:

   | Option | Graph |
   |--------|-------|
   | 1 | Marks Class Count |
   | 2 | Marks Class Semester-wise |
   | 3 | Marks Class Gender-wise |
   | 4 | Marks Class Nationality-wise |
   | 5 | Marks Class Grade-wise |
   | 6 | Marks Class Section-wise |
   | 7 | Marks Class Topic-wise |
   | 8 | Marks Class Stage-wise |
   | 9 | Marks Class Absent-Days-wise |
   | 10 | No graph (continue to model training) |

3. The script trains **Decision Tree, Random Forest, Perceptron, Logistic Regression and MLP**, and prints a classification report and accuracy for each.
4. It asks: *"Do you want to test specific input (y or n)?"* If you enter `y`, you give student details and every model predicts the class.

---

### Method 2 — `app.py` (Flask web app)

A browser-based interface that predicts performance with the saved **MLP neural network**.

```bash
# Step 1: train and save the models (the .pkl files are already included,
# but re-run this if you get a model/version error)
python src/train_models.py

# Step 2: start the web app
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

**Inputs on the form:**

| Field | Valid range |
|-------|-------------|
| Raised Hands | 0 – 100 |
| Visited Resources | 0 – 99 |
| Discussion Score | 1 – 99 |
| Student Absence Days | `Under-7` / `Above-7` |

The app validates the input and returns the predicted class (Low / Medium / High Performance) with a **confidence estimate** from the model's predicted probability.

---

## 🧩 Modular ML Pipeline (`src/`)

Run these from the project root, in this order if you want to see each stage:

```bash
python src/inspect_data.py     # 1. Explore the dataset
python src/preprocessing.py    # 2. Clean + encode data
python src/split_data.py       # 3. Train/test split
python src/train_models.py     # 4. Train, compare, save models
python src/predict.py          # 5. Predict one student from the terminal
```

| Script | Responsibility |
|--------|----------------|
| `inspect_data.py` | Prints shape, head, info, null counts, duplicates, class distribution and statistics |
| `preprocessing.py` | Removes duplicates, checks nulls, selects the 4 features, encodes `StudentAbsenceDays` and `Class`, validates ranges |
| `split_data.py` | 70/30 split with `random_state=42` and `stratify=y` |
| `train_models.py` | Trains 5 models, prints reports and a ranked comparison, saves `.pkl` files |
| `predict.py` | Validates console input and predicts with the saved MLP |

---

## 🔬 Machine Learning Workflow

```
AI-Data.csv
    │
    ▼
Remove duplicates → Check nulls → Select 4 features
    │
    ▼
Encode:  StudentAbsenceDays: Above-7 = 0, Under-7 = 1
         Class:              L = 0, M = 1, H = 2
    │
    ▼
Stratified split: 70% train / 30% test (random_state = 42)
    │
    ▼
Train 5 models  (scaling with StandardScaler for Perceptron, LR, MLP)
    │
    ▼
Evaluate (accuracy + classification report) → Save with joblib
    │
    ▼
Predict via  predict.py (CLI)  or  app.py (Flask)
```

**Models and settings (`src/train_models.py`):**

| Model | Configuration |
|-------|---------------|
| Decision Tree | `random_state=42` |
| Random Forest | `n_estimators=100`, `random_state=42` |
| Perceptron | `StandardScaler` + `Perceptron(random_state=42)` |
| Logistic Regression | `StandardScaler` + `LogisticRegression(max_iter=1000)` |
| MLP Neural Network | `StandardScaler` + `MLPClassifier(hidden_layer_sizes=(100,), max_iter=3000, learning_rate_init=0.001, random_state=42)` |

---

## 📈 Results

Test accuracy from `python src/train_models.py` (478 unique rows after de-duplication, 144 test samples):

| Rank | Model | Accuracy |
|------|-------|----------|
| 🥇 | **MLP Neural Network** | **75.69%** |
| 🥈 | Logistic Regression | 73.61% |
| 🥉 | Random Forest | 70.83% |
| 4 | Perceptron | 64.58% |
| 5 | Decision Tree | 62.50% |

The **MLP Neural Network** performs best and is the model used by the web app and `predict.py`.

> Exact numbers can vary slightly with library versions. `Project.py` uses a different, unshuffled split and no feature scaling, so its accuracies differ from the table above.

---

## ⚠️ Known Limitations

- `Project.py` must be run from the `dataset/` folder and needs `pandas<3`.
- In `Project.py`, the Logistic Regression accuracy line prints the Perceptron's value (variable typo `accP` instead of `accL`).
- In `Project.py`, the data split is not shuffled (`u.shuffle(data)` result is not assigned), and its manual-test label mapping (0→H, 1→M, 2→L) does not match the `LabelEncoder` order (H=0, L=1, M=2). Use `app.py` or `src/predict.py` for reliable predictions.
- Only 4 features are used; the dataset is small (480 rows), so accuracy is limited to roughly 75%.
- The `venv/` folder should not be committed to Git; it is already listed in `.gitignore`.

---

## 🔮 Future Improvements

- Add cross-validation and hyperparameter tuning (GridSearchCV)
- Add confusion-matrix and feature-importance plots, saved to `reports/`
- Test more features (gender, parent satisfaction, announcements viewed)
- Fix the `Project.py` issues listed above
- Deploy the Flask app (Render / Railway / Hugging Face Spaces)

---

## 👤 Author

**Your Name**
GitHub: [@your-username](https://github.com/your-username)

---

⭐ If you found this project helpful, consider giving it a star!