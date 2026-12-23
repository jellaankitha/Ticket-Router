
# TicketRouter – AI-Based Customer Support Ticket Classification

## Project Overview
TicketRouter is an AI-based system that automatically classifies customer support tickets into appropriate categories. It helps organize customer queries and makes ticket management more efficient.

## Objectives
- Automatically classify customer support tickets.
- Reduce manual ticket categorization.
- Improve customer support workflow.
- Track model performance and experiments.

## Technologies Used
- Python
- PyTorch
- Scikit-learn
- Pandas
- Hugging Face Datasets
- MLflow
- DVC
- Git and GitHub

## Dataset
Dataset: Tobi-Bueck/customer-support-tickets from Hugging Face.

The project uses six customer support categories:
1. Technical Support
2. Product Support
3. Customer Service
4. IT Support
5. Billing and Payments
6. Returns and Exchanges

## Models
Two classification approaches are implemented:

1. TF-IDF with Logistic Regression (Baseline Model)
2. FastText-style neural network using PyTorch EmbeddingBag

## Project Structure

```text
Ticket-Router/
├── src/
├── data/
│   └── prepared/
├── models/
├── metrics/
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── requirements.txt
└── README.md
