# Learning job

`learn.py` turns the app's ratings into a report and proposed lessons; `learn.yml` runs it every Monday as a
GitHub Action and opens a pull request. Nothing reaches the app until a person merges that pull request.

Set-up (in a **private** repository, because it will hold people's questions):
1. Put `learn.py` at the repository root and `learn.yml` in `.github/workflows/`.
2. Copy `templates/rules.md` and `templates/settings.json` to `learned/`.
3. Add the repository secret `GROQ_API_KEY` (Settings -> Secrets and variables -> Actions).
4. Settings -> Actions -> General: allow read and write permissions and allow GitHub Actions to create pull requests.
5. Give the app a fine-grained token for that repository only (Contents: read and write) in its Streamlit secrets:
   ```toml
   [feedback]
   repo = "OWNER/mozeai-feedback"
   token = "github_pat_..."
   ```

Keys are read only from environment variables and GitHub secrets; none are stored in these files.
`python learn.py --no-llm` runs everything except the rule proposals, without any key.
