# ✈️ Airline Sentiment Analysis Using Machine Learning

## 📌 Project Overview
Airline Sentiment Analysis is a Machine Learning and Natural Language Processing (NLP) project that analyzes customer feedback about airlines through tweets and classifies them into three categories: Positive, Negative, and Neutral.

The project uses TF-IDF vectorization and Logistic Regression to predict customer sentiment through an interactive Streamlit web application.

## 🎯 Objectives
- Analyze customer opinions about airline services.
- Classify tweets into Positive, Negative, and Neutral sentiments.
- Identify common customer complaints and satisfaction patterns.
- Build an interactive application for real-time sentiment prediction.

## 📂 Dataset
**Dataset:** Twitter US Airline Sentiment

Selected features:
- `text` – Customer tweet.
- `airline_sentiment` – Sentiment category.
- `airline` – Airline name.
- `negativereason` – Reason for negative feedback.
- `retweet_count` – Number of retweets.

**Dataset after cleaning:** 14,427 rows and 5 columns.

## 🛠️ Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Logistic Regression
- Multinomial Naive Bayes
- Random Forest
- Joblib
- Streamlit

## ⚙️ Project Workflow
1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Text Cleaning
5. TF-IDF Feature Extraction
6. Model Training
7. Model Evaluation
8. Model Saving using Joblib
9. Streamlit Application Development

## 🤖 Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 79.66% |
| Random Forest | 75.74% |
| Multinomial Naive Bayes | 69.37% |

**Best Model:** Logistic Regression

## 🌐 Streamlit Application
The application allows users to enter airline-related tweets and receive:
- Predicted sentiment.
- Confidence scores.
- Processed tweet text.
- Sentiment classification results.

## 🚀 Run Locally

Clone the repository:

```bash
git clone https://github.com/laxmi9405/Airline-Sentiment-Analysis.git
```

Navigate to the project folder:

```bash
cd Airline-Sentiment-Analysis
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
Airline-Sentiment-Analysis/
│
├── app.py
├── requirements.txt
├── airline_sentiment_model.pkl
├── .gitignore
├── .gitattributes
└── README.md
```

## 🔮 Future Improvements
- Improve sarcasm detection.
- Experiment with advanced NLP models.
- Increase prediction accuracy.
- Add interactive visualizations and airline comparisons.

## 👩‍💻 Author
**Laxmi Nagansure**

GitHub: https://github.com/laxmi9405

---

⭐ If you find this project useful, feel free to explore the repository and share your feedback!