# Deploy LearnerAI on Streamlit Community Cloud

This repository is a single Streamlit application. The entry point is `app.py`; it does not require a separate React frontend, Express server, or FastAPI service.

## 1. Security before publishing

- Do not upload `.env` to GitHub. It is intentionally excluded from the deployment bundle.
- The original uploaded archive contained non-empty Groq and Google API credential fields. Treat those credentials as exposed: revoke/rotate them in the provider consoles before using the project online.
- Store the replacement Groq key in Streamlit Community Cloud **Advanced settings → Secrets**, not in source code or a committed file.
- `.streamlit/secrets.toml` is ignored by Git. Never commit it.

## 2. Push the project to GitHub (Windows PowerShell)

Extract this project, open PowerShell in the `agentic_pro` folder, then run:

```powershell
git init
git add .
git status
# Confirm that .env and .streamlit/secrets.toml are NOT listed.
git commit -m "Prepare Agentic Pro for deployment"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/agentic-pro.git
git push -u origin main
```

Create the empty GitHub repository first. Do not add a README, license, or .gitignore at GitHub creation time if you already have these files locally.

## 3. Deploy on Streamlit Community Cloud

1. Sign in at <https://share.streamlit.io/> with GitHub.
2. Choose **Create app** → **Yup, I have an app**.
3. Select the repository, branch `main`, and main file path `app.py`.
4. Open **Advanced settings** and select Python **3.12**.
5. Paste secrets in TOML format, for example:

```toml
LLM_PROVIDER = "groq"
GROQ_API_KEY = "PASTE_YOUR_NEW_GROQ_KEY_HERE"
```

6. Save and deploy. Community Cloud installs packages from `requirements.txt`.

## 4. Optional: lower-memory retrieval mode

The default configuration uses Hugging Face sentence embeddings and a cross-encoder reranker. These download model weights and use additional RAM. If the Community Cloud app reaches its resource limit, add the following to the app's Secrets (or use the same environment variables locally):

```toml
EMBEDDING_PROVIDER = "fake"
RERANKER = "lexical"
```

This fallback avoids downloading the embedding and cross-encoder models. BM25 and lexical reranking remain available, but semantic retrieval quality is reduced. Prefer the default configuration when the deployed instance has sufficient resources.

## 5. Smoke-test the deployed app

- Open the app and load the sample ML notes.
- Generate a learning pack using the beginner sample learner.
- Confirm diagnosis, curriculum, explanations, assignments, quiz, evidence, and agent trace render.
- Submit quiz answers and click **Adapt** to generate the next plan version.
- Test Markdown and JSON downloads.
- Test file upload with a small PDF or TXT file.
- Check application logs if deployment or model loading fails.

## 6. Important hosting limitations

- Community Cloud apps may sleep after inactivity and have CPU/RAM limits; the first model download and index build can be slow.
- Temporary uploads, session state, `MemorySaver`, and the local SQLite database (`storage/learnerai.db`) reside on the container filesystem, which resets on full app reboot/redeploy. Guest mode requires no account, and registered accounts persist within the active container lifecycle.
- Uploaded documents are processed by the app and relevant retrieved text may be sent to the configured external LLM provider. Avoid confidential student records in a public demo.

Official guides: <https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy> and <https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management>.
