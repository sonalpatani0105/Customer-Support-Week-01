# Week 01 — Collect Anonymized Support Tickets and Define Category, Intent and Urgency Labels

## Overview
This task focuses on collecting and preparing anonymized customer support tickets, developing structured classification taxonomies, auditing label coverage, and examining data identifiers for independent dataset grouping.

## Objectives
- Collect and inspect anonymized support ticket data.
- Define issue categories and customer intent taxonomies.
- Establish urgency and priority labels.
- Audit label coverage, distribution, and consistency.
- Examine identifiers and potential data leakage.
- Prepare structured datasets for subsequent machine learning tasks.

## Project Structure

```text id="w01str"
Week-01/
│
├── dataset/
│   └── polaris_support_tickets.csv
│
├── output/
│   ├── anonymized_support_tickets.csv
│   ├── cleaned_support_tickets.csv
│   └── support_tickets_with_urgency.csv
│
├── src/
│   ├── week01_1.ipynb
│   ├── week01_2.ipynb
│   └── week01_3.ipynb
│
└── README.md
```

## Implementation and Verification

### 1. Dataset Collection and Inspection
- Collected the anonymized customer support ticket dataset.
- Loaded and inspected the dataset using Python and Pandas.
- Examined dataset dimensions, column names, and data types.
- Identified missing values, duplicate records, and data quality issues.
- Reviewed important ticket attributes for further processing.

### 2. Issue Category Taxonomy
- Identified different types of customer support issues.
- Defined structured issue categories for ticket classification.
- Examined category distribution across the dataset.
- Reviewed category consistency and coverage.

### 3. Customer Intent Taxonomy
- Analyzed customer messages to identify their underlying intent.
- Defined intent labels to represent different customer requests and problems.
- Examined the distribution and coverage of intent labels.
- Reviewed label consistency for downstream classification.

### 4. Urgency and Priority Labeling
- Established urgency levels for customer support tickets.
- Defined priority labels based on ticket requirements.
- Applied urgency labels to the support ticket dataset.
- Examined the distribution of urgency and priority labels.

### 5. Label Coverage and Data Quality Audit
- Audited the distribution of defined categories and labels.
- Checked missing and inconsistent label values.
- Reviewed class distribution to understand potential imbalance.
- Examined the consistency of the prepared classification data.

### 6. Identifier and Data Leakage Assessment
- Inspected available ticket identifiers and dataset fields.
- Examined the availability of customer and conversation identifiers.
- Evaluated whether independent customer-level or conversation-level grouping was possible.
- Prepared the dataset for subsequent splitting and machine learning workflows.

## Verification Results

- Dataset structure and data quality were inspected.
- Issue categories, customer intents, and urgency labels were defined.
- Label coverage and distribution were examined.
- Missing and inconsistent values were reviewed.
- Available identifiers were examined for independent grouping.
- Cleaned and labeled datasets were prepared for subsequent processing.

## Key Outputs

- `anonymized_support_tickets.csv` – Anonymized support ticket dataset.
- `cleaned_support_tickets.csv` – Cleaned support ticket data.
- `support_tickets_with_urgency.csv` – Support tickets with urgency labels.

## Tools and Technologies
- Python
- Pandas
- Jupyter Notebook
- CSV
