# Information Retrieval System

A Python-based Information Retrieval (IR) system developed as an academic project. The system retrieves and ranks relevant documents based on user queries using classical Information Retrieval techniques.

## Overview

This project implements the core components of an Information Retrieval system, from document processing and indexing to document ranking and retrieval.

It also provides an interactive graphical interface built with **Streamlit**, allowing users to submit queries and explore retrieved documents.

## Features

- **Document Loading:** Load and process the document collection.
- **Positional Indexing:** Build a positional inverted index (with Apache Spark) that stores term occurrences and their positions within documents.
- **Term Frequency (TF):** Calculate raw and weighted term frequencies across documents.
- **Document Statistics:** Calculate document frequency (DF) and inverse document frequency (IDF).
- **TF-IDF Weighting:** Calculate TF-IDF weights for terms in documents.
- **Document Normalization:** Normalize document vectors.
- **Query Processing:** Phrase queries, Boolean AND, Boolean AND NOT and free-text queries.
- **Similarity Calculation:** Measure query-document similarity using cosine similarity.
- **Document Ranking:** Rank retrieved documents according to their similarity scores.
- **Graceful handling of unknown words:** a query that matches nothing (for example a word that is not in the dataset) shows "No documents were found" instead of an error.
- **Graphical User Interface:** Interactive search experience using Streamlit.

## Project Structure

```text
IR-Project/
│
├── dataset/
│   └── d1.txt ... d10.txt
│
├── src/
│   └── ir_system/
│       ├── __init__.py
│       │
│       ├── indexing/
│       │   ├── __init__.py
│       │   ├── document_loader.py
│       │   └── positional_index.py
│       │
│       ├── weighting/
│       │   ├── __init__.py
│       │   ├── term_frequency.py
│       │   ├── document_statistics.py
│       │   ├── tfidf.py
│       │   └── normalization.py
│       │
│       ├── retrieval/
│       │   ├── __init__.py
│       │   ├── query_processor.py
│       │   ├── similarity.py
│       │   └── ranking.py
│       │
│       └── application_controller.py
│
├── gui/
│   ├── app.py
│   └── components/
│       ├── __init__.py
│       ├── search.py
│       ├── results.py
│       └── statistics.py
│
├── output/
│   ├── positional_index/
│   ├── tf_matrix/
│   ├── df_idf/
│   ├── tfidf_matrix/
│   ├── normalized_matrix/
│   └── query_results/
│
├── tests/
│   ├── __init__.py
│   ├── test_indexing.py
│   ├── test_weighting.py
│   ├── test_normalization.py
│   ├── test_retrieval.py
│   └── test_application.py
│
├── main.py
├── requirements.txt
└── README.md
```

## Technologies

- **Python** – Core implementation.
- **Apache Spark (PySpark)** – Positional index construction. Requires Java. If Spark cannot start, the system automatically builds the same index in plain Python.
- **NumPy** – Numerical computations.
- **Pandas** – Data processing and matrix representation.
- **Streamlit** – Graphical user interface.
- **Pytest** – Unit testing.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/USERNAME/information-retrieval-system.git
cd information-retrieval-system
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Application

### Streamlit interface

Launch the interface from the project root:

```bash
streamlit run gui/app.py
```

The application opens in your default browser.

### Command line

```bash
python main.py
```

This runs the four assigned queries, prints every table, and saves the positional index, TF, DF/IDF, TF-IDF, vector lengths, normalized matrix and query results into the `output/` folder.

## Query Syntax

| Query type | Example |
|---|---|
| Phrase | `"patient care"` |
| Boolean AND | `"patient care" AND "medical research"` |
| Boolean AND NOT | `"patient care" AND NOT "medical research"` |
| Free text | `patient monitoring` |

Words that do not exist in the dataset return "No documents were found for this query."

## Testing

Run the test suite from the project root:

```bash
pytest
```

## Project Scope

This project focuses on implementing and understanding fundamental Information Retrieval concepts, including indexing, term weighting, vector space representation, similarity measurement, and ranked retrieval.

## Contributors

Developed as part of the Information Retrieval course project.

## License

This project is developed for academic and educational purposes.