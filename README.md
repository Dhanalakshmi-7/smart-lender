# Smart Lender – Loan Approval Prediction System

Smart Lender is a machine learning–powered web application that predicts
the creditworthiness of loan applicants, helping banks and financial
institutions make faster, data-driven loan approval decisions.

The system evaluates applicant data (income, credit history, employment
status, education, property area, etc.) using four classification models —
**Decision Tree, Random Forest, K-Nearest Neighbors, and XGBoost** — and
serves real-time predictions through a Flask web interface.

## Results

| Model          | Train Accuracy | Test Accuracy |
|----------------|-----------------|----------------|
| Decision Tree  | 91.9%           | 86.2%          |
| Random Forest  | 96.9%           | 88.6%          |
| KNN            | 74.3%           | 71.5%          |
| **XGBoost**    | **98.8%**       | **91.1%**      |

XGBoost was selected as the production model based on test accuracy.

## Project Structure

```
smart_lender/
├── app.py                     # Flask application
├── data/
│   ├── generate_data.py       # Dataset generation
│   └── loan_data.csv          # Applicant dataset
├── model/
│   ├── preprocessing.py       # Cleaning + encoding pipeline
│   ├── train_model.py         # Trains all 4 models, saves the best
│   ├── smart_lender_model.pkl # Serialized best model + encoders
│   └── metrics.json           # Accuracy comparison across models
├── templates/
│   ├── index.html             # Input form
│   └── result.html            # Prediction result page
├── static/
│   └── style.css
├── requirements.txt
└── README.md
```

## Features Used

Gender, Marital Status, Dependents, Education, Self-Employment status,
Applicant Income, Coapplicant Income, Loan Amount, Loan Term, Credit
History, and Property Area.

## How to Run Locally

```bash
# 1. Create environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Regenerate data and retrain models
python data/generate_data.py
cd model && python train_model.py && cd ..

# 4. Run the Flask app
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

## Tech Stack

- **Language:** Python
- **ML Libraries:** scikit-learn, XGBoost, pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Web Framework:** Flask
- **Deployment target:** IBM Cloud

## Use Case Scenarios

1. **Fast-track approval** — Salaried applicant with good credit history
   and stable income gets an instant high-confidence approval.
2. **High-risk detection** — Self-employed applicant with irregular
   income and no credit history is flagged for manual review.
3. **Batch evaluation** — Analysts use the model to quickly triage large
   volumes of applications during high-demand periods.
