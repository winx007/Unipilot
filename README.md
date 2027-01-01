# UniPilot

UniPilot is a local-first student workspace that brings academic prediction, campus information retrieval, and study planning into one application.

**Project showcase:** [unipilot-showcase.vercel.app](https://unipilot-showcase.vercel.app)

**Project presentation:** [UniPilot_Project_Overview.pptx](presentation/UniPilot_Project_Overview.pptx)

## Modules

- **GPA Predictor** — estimates GPA with the TabPFN hosted prediction API.
- **Well-Being & Stress** — estimates a stress score with the TabPFN hosted prediction API.
- **University RAG** — searches an indexed university document collection and answers questions with retrieved context.
- **AI Study Scheduler** — manages subjects, study preferences, weekly availability windows, tasks, and generated study sessions.
- **Profile and sign-in** — a single local account protects the application modules on the machine running the backend.

The frontend is plain HTML, CSS, and JavaScript. A FastAPI backend serves the pages and JSON APIs. Scheduler data and local account credentials are stored in SQLite.

## Requirements

- Python 3.11 or 3.12
- A TabPFN API token for GPA and well-being predictions
- An LLM provider configuration for University RAG answers
- Authorized university documents and a matching FAISS index to use the University RAG module

## Run locally on Windows PowerShell

From this project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `TABPFN_TOKEN`. Set the RAG provider values if you want to use a hosted LLM. Then start the app:

```powershell
python -m uvicorn main:app --app-dir main_Backend --env-file .env --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. On first launch, create the local username and PIN. The API documentation is at <http://127.0.0.1:8000/docs> after the backend starts.

The GPA and well-being modules use the CSV training datasets in `model_trainings/` to initialize TabPFN API models. Their former local pickle artifacts are optional and are not loaded by the current API-only prediction service. Prediction still requires `TABPFN_TOKEN`.

### Optional local pickle files

The two legacy model files are available in the [UniPilot Google Drive folder](https://drive.google.com/drive/folders/1vD1KVQgjTNr1_24Ul0G10fxGQ-bXHJxG?usp=sharing). If you download them for local archival or future local-model support, place them at these exact paths:

| Downloaded file | Local path |
| --- | --- |
| `best_gpa_model.pkl` | `model_trainings/gpa model/best_gpa_model.pkl` |
| `best_wellbeing_stress_model.pkl` | `model_trainings/well-being model/best_wellbeing_stress_model.pkl` |

These files are excluded from Git because they are large. Adding them at those paths does not switch the current predictors away from TabPFN API inference.

## University RAG data

The RAG source documents, generated FAISS index, embedding cache, and RAG logs are local data and are intentionally excluded from this source repository. Only use documents you are authorized to process. Place the corpus under `university rag/pafiast_documents/rag_documents/`, grouped by the categories expected by `university rag/rag/config.py`, and build a matching index with `university rag/pafiast-university-docs-faiss-vector-db-kaggle.ipynb`. The index and metadata belong under `university rag/pafiast_vector_db/`.

RAG settings can be supplied in the root `.env` file with `RAG_LLM_PROVIDER`, `RAG_LLM_BASE_URL`, `RAG_LLM_MODEL`, `RAG_LLM_API_KEY`, and `RAG_EMBEDDING_MODEL`. Keep provider tokens out of source files.

## Project layout

```text
main_Frontend/       HTML, CSS, JavaScript, and HUD graphics
main_Backend/        FastAPI app, API routers, authentication, and services
ai_study_scheduler/  Scheduler models, SQLite repository, workflows, and tests
model_trainings/     Predictor training data and notebooks
university rag/      University RAG implementation and index-building notebook
```

Runtime databases, uploads, generated summaries, model caches, local credentials, virtual environments, and private document corpora are ignored by Git. They are created or supplied locally as needed.

## Checks

Run the scheduler unit suite with:

```powershell
python -m pytest ai_study_scheduler/tests
```

`main_Backend/verify_backend.py` exercises the integrated APIs. Full verification requires a valid TabPFN token and a configured University RAG corpus/index and provider.

## Security and scope

UniPilot is configured for local use. Its single-account PIN login is not a substitute for production identity management, and the development CORS policy should be tightened before any network deployment. Store API credentials only in an ignored `.env` file or in the process environment.
