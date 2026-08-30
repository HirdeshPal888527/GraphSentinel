# Graph-Based Financial Fraud Detection

An end-to-end financial fraud detection system combining **transaction-level machine learning, graph-based account analysis, rule-based fraud detection, and GraphSAGE-based graph learning**, exposed through a FastAPI backend and React dashboard.

The project explores how financial transactions can be analyzed not only as individual records, but also as relationships between accounts. It combines conventional machine learning with graph structure to identify suspicious transactions and accounts and provide interpretable risk signals.

---

## Overview

Financial fraud is often difficult to identify from individual transactions alone. Suspicious activity can emerge from relationships between accounts, repeated transfers, unusual transaction patterns, and groups of interconnected accounts.

This project approaches the problem from three complementary perspectives:

1. **Transaction-level machine learning** for classifying individual transactions.
2. **Graph-based analysis** for identifying suspicious account relationships and network patterns.
3. **Graph Neural Networks** using GraphSAGE to experiment with learning representations from transaction graphs.

The resulting predictions and analysis are exposed through a **FastAPI backend** and visualized through a **React-based fraud investigation dashboard**.

```text
                         Transaction Dataset
                                │
                     ┌──────────┴──────────┐
                     │                     │
                     ▼                     ▼
              Feature Engineering     Graph Construction
                     │                     │
                     ▼                     ├── PageRank
              ML Classification           ├── Communities
                     │                     └── Cycles
             ┌───────┴───────┐
             │               │
             ▼               ▼
       Logistic Regression  Random Forest
             │               │
             └───────┬───────┘
                     │
                     ▼
              Fraud Prediction
                     │
                     ├───────────────┐
                     │               │
                     ▼               ▼
              GraphSAGE GNN     Rule-Based Signals
                     │               │
                     └───────┬───────┘
                             ▼
                       FastAPI Backend
                             │
                             ▼
                     React Dashboard
```

---

## Project Objectives

* Detect fraudulent financial transactions.
* Engineer transaction-level features that capture suspicious behavior.
* Represent financial transactions as account-to-account graphs.
* Identify suspicious accounts using graph structure.
* Detect circular transaction patterns and suspicious communities.
* Compare classical ML models with a GraphSAGE-based model.
* Provide interpretable reasons behind transaction risk.
* Serve predictions through a REST API.
* Build an analyst-oriented dashboard for investigating suspicious activity.

---

## Dataset

The project uses the **Kaggle Online Payment Fraud Detection** dataset.

The dataset contains simulated financial transactions with information about:

* Transaction type
* Transaction amount
* Sender account
* Receiver account
* Sender balance before transaction
* Sender balance after transaction
* Receiver balance before transaction
* Receiver balance after transaction
* Fraud label
* Source-system fraud flag

Important columns include:

```text
step
type
amount
nameOrig
oldbalanceOrg
newbalanceOrig
nameDest
oldbalanceDest
newbalanceDest
isFraud
isFlaggedFraud
```

The raw dataset is intentionally not committed to the repository.

Place the dataset locally at:

```text
data/raw/transactions.csv
```

---

## Feature Engineering

The transaction-level ML pipeline uses the original transaction attributes together with engineered fraud indicators.

### Origin Balance Error

Measures the difference between the expected and observed sender balance:

```text
|oldbalanceOrg - amount - newbalanceOrig|
```

A large mismatch can indicate unusual or inconsistent transaction behavior.

### Destination Balance Error

Measures the difference between the expected and observed receiver balance:

```text
|oldbalanceDest + amount - newbalanceDest|
```

### Origin Account Emptied

A binary feature indicating whether a transaction effectively empties the sender's account.

```text
oldbalanceOrg > 0
newbalanceOrig = 0
amount >= 90% of oldbalanceOrg
```

### High-Risk Transaction Type

Transactions of type:

```text
TRANSFER
CASH_OUT
```

are marked with an additional risk indicator.

### Amount-to-Balance Ratio

Normalizes the transaction amount relative to the sender's previous balance:

```text
amount / (oldbalanceOrg + 1)
```

The API reproduces these transformations during inference so that submitted transactions receive the same feature representation used by the model.

---

## Graph Representation

Transactions are represented as relationships between accounts.

### Basic Graph

```text
Sender Account ─────────► Receiver Account
                         │
                         ├── transaction amount
                         ├── transaction count
                         └── fraud information
```

Each account becomes a graph node.

Each transaction creates a directed edge from the sender to the receiver.

Repeated transactions between the same accounts are aggregated by updating the edge's:

* Total amount
* Transaction count
* Fraud indicator

The graph is implemented using NetworkX.

---

## Graph Analysis

The project uses graph structure to generate additional evidence about potentially suspicious accounts.

### Degree Analysis

Accounts with unusually high numbers of incoming or outgoing relationships can be investigated as potentially suspicious nodes.

### PageRank

PageRank is used to measure the relative importance of accounts within the transaction network.

### Community Detection

Accounts are grouped into communities to identify clusters of strongly connected transaction activity.

Community-level fraud concentration can then contribute to account and transaction risk scoring.

### Circular Transaction Detection

Accounts participating in circular money movement can receive additional risk evidence.

These graph signals are combined with transaction-level evidence to rank suspicious accounts.

---

## Rule-Based Fraud Detection

The rule-based detector provides an interpretable risk score in addition to machine learning predictions.

Signals include:

* Known fraud label
* Source-system fraud flag
* Extremely large transaction amount
* `TRANSFER` or `CASH_OUT` transaction type
* Origin account being emptied
* Origin balance mismatch
* Destination balance mismatch
* Circular transaction participation
* High-fraud transaction communities

Each transaction receives:

```text
fraud_risk_score
fraud_reasons
risk_level
```

Risk levels are defined as:

```text
Score >= 70   → High
Score >= 40   → Medium
Score < 40    → Low
```

This provides an interpretable layer around the numerical model predictions.

---

# Machine Learning

The project evaluates both conventional machine learning and graph-based learning approaches.

## Logistic Regression

Logistic Regression is used as a simple baseline for transaction-level fraud classification.

It provides a useful reference point for evaluating whether more complex models improve fraud detection.

## Random Forest

Random Forest is the primary transaction-level ML model currently used by the backend.

It is trained using engineered transaction features and provides fraud probabilities through `predict_proba()`.

The stored experiment selected Random Forest as the best-performing baseline.

## GraphSAGE

GraphSAGE is used to investigate whether graph structure can improve fraud detection.

The graph-learning pipeline represents:

```text
Account
   │
   ├── sends ───────► Transaction
   │
   └── receives ◄──── Transaction
```

The implementation uses:

* PyTorch
* PyTorch Geometric
* `HeteroData`
* `SAGEConv`
* `HeteroConv`

The GraphSAGE model operates on transaction/account relationships rather than treating every transaction as completely independent.

---

## Model Comparison

The stored experiment used:

* **200,000 transactions**
* **150,000 training rows**
* **50,000 test rows**
* **147 fraud cases**
* Fraud rate of approximately **0.0735%**

| Model               |  Precision |     Recall |         F1 | Average Precision |      ROC-AUC |
| ------------------- | ---------: | ---------: | ---------: | ----------------: | -----------: |
| Logistic Regression |     0.0096 |     1.0000 |     0.0189 |            0.2909 |       0.9953 |
| Random Forest       | **1.0000** | **0.9730** | **0.9863** |        **0.9947** | **0.999995** |
| GraphSAGE           |     0.8500 |     0.7083 |     0.7727 |            0.8213 |       0.9605 |

The current experiment therefore identifies **Random Forest as the strongest stored model**.

GraphSAGE is included as an experimental graph-learning approach rather than being presented as the best-performing model.

> Because the dataset is extremely imbalanced, accuracy alone is not a sufficient measure of fraud-detection quality. Precision, recall, F1, average precision, and ROC-AUC are reported instead.

---

# Prediction API

The backend is implemented using **FastAPI**.

### Available Endpoints

| Endpoint                   | Purpose                               |
| -------------------------- | ------------------------------------- |
| `GET /`                    | Project and model summary             |
| `GET /health`              | Backend and artifact health           |
| `GET /metrics`             | Stored model evaluation metrics       |
| `GET /metrics/elliptic`    | Elliptic model metrics                |
| `GET /predictions/top`     | Retrieve stored high-risk predictions |
| `GET /features/importance` | Retrieve feature importance           |
| `POST /predict`            | Score an individual transaction       |

Interactive API documentation is automatically available through FastAPI:

```text
http://127.0.0.1:8000/docs
```

---

## Prediction Response

A transaction submitted to:

```text
POST /predict
```

is processed through the same engineered feature pipeline before being passed to the selected model.

The response contains:

```json
{
  "fraud_probability": 0.91,
  "predicted_is_fraud": 1,
  "risk_level": "High",
  "model_used": "Random Forest",
  "top_reasons": [
    "High-risk transaction type",
    "Origin account emptied after transaction",
    "Model probability is in high-risk range"
  ]
}
```

The API therefore provides both:

* Numerical model output
* Human-readable risk explanations

---

# Dashboard

The project includes a React + Vite frontend designed as a fraud-monitoring interface.

The dashboard provides several investigation-oriented views.

### Operations Overview

Provides high-level fraud and model statistics.

### Risk Queue

Displays high-risk transactions requiring investigation.

### Transaction Details

Shows:

* Transaction information
* Risk level
* Fraud probability
* Triggered risk signals

### Transaction Scoring

Allows a user to submit transaction attributes to the backend and obtain a live prediction.

### Graph Intelligence

Provides visualization and analysis of account relationships and graph-derived information.

### Model Performance

Displays stored model evaluation results and feature importance.

### Rules & Signals

Provides visibility into the rule-based fraud detection logic.

### Case Review

Provides a frontend workflow for reviewing suspicious transactions.

---

# Project Structure

```text
graph-based-fraud-detection/
│
├── backend/
│   ├── app.py
│   ├── routes.py
│   ├── schemas.py
│   ├── services.py
│   └── requirements.txt
│
├── data/
│   ├── datasets/
│   └── processed/
│       ├── week5_feature_importance.csv
│       ├── week5_model_metrics.json
│       └── week5_top_predictions.csv
│
├── docs/
│   ├── assets/
│   ├── deployment_guide.md
│   └── final_report_notes.md
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   └── pages/
│   ├── index.html
│   ├── package.json
│   └── package-lock.json
│
├── models/
│   ├── gnn_fraud_model.pth
│   ├── gnn_scaler.pkl
│   └── week5_fraud_model.pkl
│
├── notebooks/
│
├── src/
│   ├── data_cleaner.py
│   ├── data_loader.py
│   ├── fraud_detector.py
│   ├── graph_builder.py
│   ├── advanced_graph_analysis.py
│   ├── train_ml_model.py
│   ├── train_gnn_model.py
│   ├── train_elliptic_gnn.py
│   └── run_week4_fraud_detection.py
│
├── tests/
│
├── config.py
├── requirements.txt
└── README.md
```

---

# Installation

## Requirements

* Python 3.9+
* Node.js 18+
* npm
* Git

Python dependencies include:

* pandas
* NumPy
* scikit-learn
* SciPy
* NetworkX
* python-louvain
* Plotly
* PyTorch
* PyTorch Geometric
* FastAPI
* Uvicorn
* pytest

---

## 1. Clone the Repository

```bash
git clone https://github.com/HirdeshPal888527/graph-sage-fraud-detection.git
cd graph-sage-fraud-detection
```

## 2. Create a Virtual Environment

### Windows

```powershell
python -m venv venv
venv\Scripts\activate
```

### Linux/macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

## 4. Add the Dataset

Place the dataset at:

```text
data/raw/transactions.csv
```

The raw dataset is not included in the repository.

---

# Running the Backend

From the repository root:

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

The API will run at:

```text
http://127.0.0.1:8000
```

Verify that the backend is running:

```bash
curl http://127.0.0.1:8000/health
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

---

# Running the Frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open:

```text
http://127.0.0.1:5173
```

If the backend is running on another address, configure:

```text
frontend/.env
```

with:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

---

# Training the Models

## Classical ML

Run:

```bash
python src/train_ml_model.py
```

This trains and evaluates the transaction-level ML models and generates model evaluation artifacts.

## GraphSAGE

Run:

```bash
python src/train_gnn_model.py
```

The GraphSAGE pipeline performs:

1. Transaction loading
2. Feature engineering
3. Account/transaction graph construction
4. Heterogeneous graph creation
5. Train/test mask generation
6. GraphSAGE training
7. Threshold selection
8. Model evaluation
9. Model and scaler serialization

---

# Testing

Run the test suite with:

```bash
pytest -q
```

For the frontend, verify the production build:

```bash
cd frontend
npm run build
```

The production build is generated under:

```text
frontend/dist/
```

---

# End-to-End Workflow

A typical execution flow is:

```text
Raw Transactions
       │
       ▼
Data Cleaning
       │
       ▼
Feature Engineering
       │
       ├─────────────────────┐
       ▼                     ▼
Transaction ML          Graph Construction
       │                     │
       ▼                     ├── PageRank
Random Forest               ├── Communities
       │                     └── Cycles
       │                     │
       └──────────┬──────────┘
                  │
                  ▼
          Fraud Risk Analysis
                  │
                  ▼
             FastAPI API
                  │
                  ▼
           React Dashboard
```

---

# Limitations

This project is an academic/student prototype and should not be considered a production banking fraud-detection system.

### Dataset

The underlying dataset is simulated and may not represent real-world financial behavior.

### Class Imbalance

Fraud represents a very small fraction of the transactions, making model evaluation challenging.

### GraphSAGE

The current GraphSAGE experiment does not outperform the Random Forest baseline.

### Model Serving

The current API's primary prediction path is based on the stored Random Forest model. GraphSAGE is included as an experimental graph-learning path.

### Case Persistence

Case-review decisions are currently handled in frontend state rather than through a persistent database.

### Security

The prototype does not currently implement:

* Authentication
* Role-based access control
* Production secrets management
* Audit logging
* Real-time transaction streaming

---

# Future Work

Possible improvements include:

* Integrating graph-derived features directly into the main ML model.
* Improving GraphSAGE architecture and node/edge representations.
* Adding temporal graph information.
* Experimenting with GAT, GCN, or other GNN architectures.
* Implementing persistent case management.
* Adding authentication and analyst roles.
* Supporting batch prediction.
* Supporting real-time transaction streams.
* Adding experiment tracking and cross-validation.
* Deploying the backend and frontend to cloud infrastructure.

---

# Technologies

### Machine Learning

* Python
* pandas
* NumPy
* scikit-learn

### Graph Machine Learning

* PyTorch
* PyTorch Geometric
* GraphSAGE
* NetworkX

### Graph Analysis

* PageRank
* Community Detection
* Circular Pattern Detection

### Backend

* FastAPI
* Uvicorn

### Frontend

* React
* Vite
* JavaScript
* Lucide React

### Testing

* pytest

---

# References

* Kaggle — Online Payment Fraud Detection Dataset
* Hamilton, Ying & Leskovec — *Inductive Representation Learning on Large Graphs*
* PyTorch Geometric
* NetworkX
* FastAPI

---

# Disclaimer

This project is intended for **academic and educational purposes**.

The predictions, risk scores, and model metrics presented by this project should not be used as the sole basis for real-world financial, banking, or fraud-investigation decisions.

---

# Author

**Hirdesh Pal**

GitHub: [HirdeshPal888527](https://github.com/HirdeshPal888527)

Repository: [graph-based-fraud-detection](https://github.com/HirdeshPal888527/graph-sage-fraud-detection)
