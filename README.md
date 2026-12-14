<div align="center">

# 🧠 Mental Health Text Classification

**Detecting depression-related language in Reddit posts with TF-IDF and classic ML, plus a small Streamlit demo.**

![Python](https://img.shields.io/badge/Python-3-264653?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20ML-2a9d8f?style=flat-square&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/demo-Streamlit-e76f51?style=flat-square&logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/best%20accuracy-95.6%25-f4a261?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-e9c46a?style=flat-square)

</div>

---

## 📌 In short

- **Data:** 7,731 Reddit posts, labelled depression (3,831) or not (3,900)
- **Features:** TF-IDF over the 5,000 most frequent words
- **Models:** Multinomial Naive Bayes, Logistic Regression, Random Forest
- **Best result:** Random Forest, **95.6% test accuracy**; the saved model powers the demo app

> ⚠️ This is a student NLP project, not a diagnostic tool.

## 📊 Results

Test set: 1,547 posts (20% split, `random_state=42`).

| Model | Accuracy | Precision (depression) | Recall (depression) |
|:--|:--:|:--:|:--:|
| Multinomial Naive Bayes | 88.9% | 0.83 | 0.98 |
| Logistic Regression | 95.4% | 0.98 | 0.92 |
| **Random Forest** | **95.6%** | **1.00** | **0.91** |

<p align="center"><img src="images/results.png" width="90%" alt="Accuracy of the three models and the Random Forest confusion matrix"></p>

The Random Forest almost never raises a false alarm (3 out of 783 normal posts), but it misses about 9% of depression posts (65 out of 764).

## 🔍 What the data looks like

<p align="center">
  <img src="images/class_distribution.png" width="45%" alt="Number of depression and non-depression posts">
  <img src="images/length_vs_label.png" width="45%" alt="Post length by label">
</p>

The two classes are balanced, but their lengths are very different: non-depression posts have a median of **13 words**, while depression posts have a median of **78 words**. Part of the high accuracy probably comes from this length gap rather than from understanding the text itself (see limitations).

## 🚀 Quick start

```bash
git clone https://github.com/ananya-csai/mental-health-prediction-nlp.git
cd mental-health-prediction-nlp
pip install -r requirements.txt

streamlit run app/app.py      # demo app using the saved model
python train_model.py         # retrain all three models, save the Random Forest, redraw images/results.png
```

The full analysis (EDA, training, evaluation) is in [`notebooks/Mental_Health_Prediction.ipynb`](notebooks/Mental_Health_Prediction.ipynb).

## ⚙️ How it works

1. **Cleaning:** lowercase, remove URLs, keep letters only. The same function is used in training and in the app.
2. **Features:** `TfidfVectorizer(max_features=5000)`
3. **Split:** 80% train / 20% test
4. **Training:** Naive Bayes, Logistic Regression and Random Forest with default settings
5. **Saving:** the Random Forest and the vectorizer are pickled into `models/`, and the app loads them

## ⚠️ Limitations

- **Length shortcut:** the length gap between classes means the model partly learns "long post means depression". In the demo, a short sentence is usually labelled not depression even when its wording is clearly negative
- **Single source:** all posts come from Reddit, and the labels are not clinical diagnoses, so results may not carry over to other platforms
- **Minor leakage:** the TF-IDF vocabulary is fit on all posts before the train/test split
- **No context:** bag-of-words features ignore word order, sarcasm and negation

## 📁 Project structure

```
app/app.py                     Streamlit demo
data/                          Reddit depression dataset (CSV)
images/                        EDA charts and results figure
models/                        saved Random Forest + TF-IDF vectorizer
notebooks/                     full analysis notebook
train_model.py                 reproducible training script
requirements.txt
```

## 📄 License

MIT, see [`LICENSE`](LICENSE).

<sub>Made by <a href="https://github.com/ananya-csai">Ananya Shukla</a> · B.Tech CSE, Manipal University Jaipur</sub>
