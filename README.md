# C++ Test Case Generator using RAG

## Overview

The **C++ Test Case Generator using Retrieval-Augmented Generation (RAG)** is an AI-powered system designed to automatically generate **manual test cases for C++ software modules** using documentation and historical defect data.

The system analyzes:

* Product manuals (PDF)
* JIRA bug reports
* Existing TestRail test cases

Using **semantic search and Large Language Models (LLMs)**, the system generates **structured manual test cases** that can be directly imported into **TestRail**.

This helps QA teams:

* Increase test coverage
* Reduce manual effort
* Identify missing test scenarios
* Generate regression test cases faster

---

# Key Features

* **RAG-based Test Generation**
  Uses document retrieval and LLMs to generate context-aware test cases.

* **Manual Test Case Format (TestRail Compatible)**
  Generates structured output with fields:

  * Title
  * Type
  * Preconditions
  * Steps
  * Expected Result

* **Document Intelligence**

  * Extracts knowledge from PDF manuals
  * Processes JIRA bug reports
  * Compares against existing test cases

* **Semantic Similarity Filtering**
  Avoids generating duplicate or redundant test cases.

* **Incremental Processing**
  Supports partial result storage and batch processing.

* **Flexible Output**
  Export generated test cases in:

  * CSV
  * Excel

---

# System Architecture

The system follows a **Retrieval-Augmented Generation pipeline**:

```
             +----------------------+
             |   Product Manuals    |
             |       (PDF)          |
             +----------+-----------+
                        |
                        v
               Document Processing
                        |
                        v
                  Chunk Creation
                        |
                        v
               Embedding Generation
                        |
                        v
                  Vector Index
                        |
                        v
       +----------------+----------------+
       |                                 |
       v                                 v
  JIRA Bug Reports                Existing Tests
       |                                 |
       +--------------+------------------+
                      |
                      v
                Context Retrieval
                      |
                      v
               LLM Test Generator
                      |
                      v
          Generated Test Cases (CSV/Excel)
```
---

<img width="1189" height="414" alt="image" src="https://github.com/user-attachments/assets/f68f7073-1acd-4efa-9f9f-1772e5d372fd" />

---

# Project Structure

```
cpp_test_generator_rag
│
├── src/
│   ├── compress_jira.py        # Compresses and cleans JIRA bug reports
│   ├── document_processor.py   # Extracts and chunks content from PDFs
│   ├── embedder.py             # Generates vector embeddings
│   ├── generator.py            # LLM-based test case generation
│   ├── jira_processor.py       # Normalizes JIRA export data
│   ├── rag_system.py           # Core RAG pipeline orchestration
│   └── semantic_diff.py        # Duplicate detection using semantic similarity
│
├── config.yaml                 # System configuration
├── environment.yml             # Conda environment definition
├── requirements.txt            # Python dependencies
├── main.py                     # Entry point for running the pipeline
└── README.md                   # Project documentation
```

---

# Installation

## 1. Clone the Repository

```bash
git clone https://github.com/sai-karthik-k/test-case-generator.git
cd cpp_test_generator_rag
```

---

## 2. Create Conda Environment

```bash
conda env create -f environment.yml
conda activate rag_project
```

---

## 3. Install Additional Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Install and Start Ollama

This project uses **Ollama** for running local LLMs.

Install Ollama:
https://ollama.ai

Pull the model used in configuration:

```bash
ollama pull llama3.1:8b
```

---

# Configuration

Edit **config.yaml** to configure models, chunking, and file paths.

Example:

```yaml
models:
  embedding: C:/Users/.../embeddinggemma-300m
  llm: llama3.1:8b
```

### Important Parameters

| Parameter                  | Description                              |
| -------------------------- | ---------------------------------------- |
| chunking.size_tokens       | Token size of document chunks            |
| chunking.overlap_tokens    | Overlap between chunks                   |
| generation.llm_temperature | Creativity level of generation           |
| generation.batch_size      | Number of test cases generated per batch |

---

# Usage

Run the system using the CLI:

```bash
python main.py --query "effects rendering edge cases"
```

### Parameters

| Parameter   | Description                      |
| ----------- | -------------------------------- |
| `--query`   | Focus area for test generation   |
| `--rebuild` | Rebuild the vector index         |
| `--format`  | Output format (`csv` or `excel`) |

Example:

```bash
python main.py --query "render effects failure scenarios" --rebuild --format excel
```

---

# Interactive File Selection

When running with `--rebuild`, the system will prompt you to select:

1. **Product Manuals (PDF)**
2. **JIRA Export CSV**
3. **Existing Test Cases CSV**

These files are used to build the retrieval index.

---

# Output

Generated test cases are saved to:

```
output/generated_tests.csv
```

or

```
output/generated_tests.xlsx
```

Example Output Format:

| Title                                                    | Type       | Preconditions                  | Steps                                 | Expected Result               |
| -------------------------------------------------------- | ---------- | ------------------------------ | ------------------------------------- | ----------------------------- |
| Verify rendering failure when GPU memory is insufficient | Functional | Rendering pipeline initialized | 1. Load heavy effects 2. Start render | Render should fail gracefully |

---

# Technologies Used

* **Python**
* **Retrieval-Augmented Generation (RAG)**
* **Sentence Transformers**
* **FAISS (Vector Search)**
* **Ollama**
* **Llama 3.1 LLM**
* **PyMuPDF**
* **Pandas**
* **Scikit-learn**

---

# Use Cases

* Automated QA test generation
* Regression test expansion
* Coverage gap detection
* Documentation-based testing
* AI-assisted QA workflows

---

# Future Improvements

* UI dashboard for QA teams
* Direct TestRail API integration
* Cloud deployment
* Multi-model support
* Automatic test prioritization
* Continuous test generation from new JIRA issues

---

# Author

**Sai Karthik Krishnam**

Data Scientist (GenAI)

---
