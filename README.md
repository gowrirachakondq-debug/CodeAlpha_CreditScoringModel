# CodeAlpha_CreditScoringModel

This repository contains **Task 1: Credit Scoring Model** completed during the CodeAlpha Machine Learning Internship.

## Project Objective
The goal of this project is to build a machine learning model that predicts an individual's creditworthiness ('Good', 'Standard', or 'Poor' credit score) based on past financial history records.

## Dataset & Feature Engineering
The model processes a structured financial dataset consisting of 100,000 entries. The following key financial features are cleaned, preprocessed, and utilized for training:
* **Age**
* **Annual Income**
* **Outstanding Debt**
* **Number of Delayed Payments**

## Machine Learning Approach
A **Random Forest Classifier** is implemented to handle multi-class prediction tasks. The data preprocessing pipeline automatically handles:
1. Stripping messy text anomalies and converting attributes to correct numerical data types.
2. Handling missing or null entries using column medians.
3. Feature scaling and mapping target variables using a `LabelEncoder`.

## Setup and Installation
1. Clone the repository into your local machine using the proper repository name structure.
2. Install all the necessary dependencies:
   ```bash
   pip install -r requirements.txt
   ## Dataset

The dataset used in this project is available on Google Drive:
https://drive.google.com/file/d/1lHMJ6d1bImgsrSyNzyV_Sk8cpSV9oGmi/view?usp=sharing


The trained model files are available on Google Drive:
https://drive.google.com/file/d/1kCm2flLFQtoYV_lEgn1nzh52nMTSoEKZ/view?usp=sharing

