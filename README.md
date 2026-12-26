# Document AI — Internship Project 2
A Django RAG MVP: upload PDF/TXT, extract text, chunk with LangChain, embed and retrieve with persistent ChromaDB, generate grounded answers via an OpenAI-compatible API, and persist questions and retrieved evidence in SQLite.

## Windows PowerShell setup (Python 3.11 recommended)
Extract the ZIP, open its document_ai folder in VS Code, then run:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```
Edit `.env` in VS Code: enter your own API key and a supported model for your provider. Do not commit the file. The example uses OpenAI; for another OpenAI-compatible provider change the base URL and model as well.
```powershell
python manage.py migrate
python manage.py runserver
```
Open http://127.0.0.1:8000/ and sign up. Upload `sample.txt` and ask “How many books may members borrow?” Expected: three books, with a source reference. Ask about an unrelated subject; expected: insufficient evidence. Chroma's default embedding model may download on first use; allow internet access. Retrieved excerpts are sent to the configured LLM provider.

## Request flow
`config/urls.py` → `documents/views.py` → `forms.py` → `models.py` / `rag/pipeline.py` → template → browser. Upload extracts pages, splits into overlapping chunks and indexes vectors per user/document. Question retrieves up to five chunks and calls the LLM. Results and sources are saved in SQLite. Chat history is displayed, but each question is independently retrieved (not conversational query rewriting).

## Verification
```powershell
python manage.py check
python manage.py test
pylint --load-plugins= --disable=missing-module-docstring,missing-class-docstring,missing-function-docstring config documents rag
```
Tests mock the AI service and cover upload, invalid file, login, owner isolation and persisted answers. The assignment asks for Pylint >8; measure the score and improve as needed. No score is claimed. The live model and embedding integration need an actual configured environment. This is local-development software, not production deployment: no OCR, async ingestion, deletion UI, rate limiting, advanced RAG evaluation or malware scanning. Failed indexing leaves a not-indexed document entry. Avoid uploading confidential material unless the configured provider is appropriate. Use a fresh database and vector store together if resetting the app.
