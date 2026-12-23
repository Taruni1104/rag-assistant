# RAG Assistant: document-retrieval learning project

A collection of small Python experiments covering the retrieval stages of retrieval-augmented generation (RAG). The scripts explore loading documents, splitting text, generating embeddings, and similarity search.

## Experiments

| File | Purpose |
| --- | --- |
| `task1_loader.py` | Download a sample PDF and load text with PyPDFLoader. |
| `task2_splitter.py` | Split sample LaTeX text with a recursive character splitter. |
| `vectordb_task.py` | Load local text, create Hugging Face embeddings, index chunks in Chroma, and retrieve matching passages. |
| `embed_query.py`, `embedding_test4.py` | Generate query embeddings with IBM watsonx in the configured Skills Network environment. |

These scripts are learning exercises rather than a single deployable chatbot or production RAG service.

## Running an experiment

Create a separate Python virtual environment and install the dependencies appropriate to the selected script. The repository's original import paths use LangChain's earlier module layout; consult the matching library versions before installing or migrating. The PDF loader requires network access. For the local vector database script, provide your own permitted text document at the path configured in the script. IBM embedding exercises require the appropriate authorized Skills Network environment.

```bash
python task2_splitter.py
```

Do not commit credentials or private source documents. Validate retrieval outputs and check sources before generating conclusions from retrieved text. No live end-to-end model test was performed during this documentation update.

## Stack
Python, LangChain, Chroma, Hugging Face embeddings, IBM watsonx.

## Reproducible offline retrieval demo

The standalone Streamlit demo combines LangChain's current text splitter with
deterministic lexical ranking on a supplied fictional policy. It shows retrieved
source chunks and ranking scores; it does not use embeddings, a generative model,
or external services. It is an educational baseline, not an implemented chatbot.

```bash
python -m pip install -r requirements-demo.txt
streamlit run demo_app.py
python -m unittest discover -s tests
```

The original Chroma, Hugging Face, and watsonx experiments remain separate and
require their own dependencies, documents and permitted provider environments.
