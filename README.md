# ❓ Quora Duplicate Question Detector

A Machine Learning and NLP-based application that identifies whether two Quora questions are duplicates by analyzing textual similarity, token overlap, fuzzy matching scores, and Bag-of-Words features.

## 🚀 Features

* Detect duplicate questions
* Advanced text preprocessing
* Token-based similarity features
* Fuzzy string matching
* Bag-of-Words vectorization
* Random Forest classification
* Interactive Streamlit interface
* Duplicate probability prediction

## 🛠️ Tech Stack

* Python
* Streamlit
* Scikit-Learn
* Pandas
* NumPy
* NLTK
* FuzzyWuzzy
* BeautifulSoup4

## 📂 Project Structure

```text
Duplicate-Question-Detection/
│
├── app.py
├── model/
│   ├── model.pkl
│   └── cv.pkl
├── utils/
│   └── helper.py
├── notebook/
│   └── Final_training.ipynb
├── requirements.txt
└── README.md
```

## ⚙️ How It Works

1. User enters two questions.
2. Questions are preprocessed and cleaned.
3. Similarity features are extracted:

   * Common words
   * Token overlap
   * Length features
   * Fuzzy matching scores
4. Questions are converted into Bag-of-Words vectors using CountVectorizer.
5. Features are passed to a trained Random Forest model.
6. The model predicts whether the questions are duplicates.

## 📊 Feature Engineering

### Basic Features

* Question length
* Word count
* Common word count
* Total word count
* Common word ratio

### Token Features

* Common non-stopword ratio
* Common stopword ratio
* Common token ratio
* First word match
* Last word match

### Length Features

* Length difference
* Average question length
* Longest common substring ratio

### Fuzzy Features

* QRatio
* Partial Ratio
* Token Sort Ratio
* Token Set Ratio

## ▶️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Duplicate-Question-Detection.git
cd Duplicate-Question-Detection
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

```bash
streamlit run app.py
```

## 🧪 Sample Input

**Question 1**

```text
How can I learn Python quickly?
```

**Question 2**

```text
What is the fastest way to learn Python?
```

**Prediction**

```text
Duplicate Question
```

## 🔮 Future Improvements

* Sentence Transformers
* BERT-based similarity detection
* REST API deployment
* Cloud deployment
* Semantic search integration

## 👩‍💻 Author

**Sneha**
B.E. Computer Science Engineering (AI & ML)

## ⭐ If you found this project useful, consider giving it a star.
