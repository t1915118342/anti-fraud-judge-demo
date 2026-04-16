# Anti-Fraud Judge Streamlit Deployment

This version is designed for **Streamlit Community Cloud** so you can publish a free public link from GitHub.

## Main file

- `streamlit_app.py`

## What this version includes

- Dashboard
- New case intake form
- Case queue
- Case detail view
- Alerts center
- Evidence brief generation
- Hybrid analytics charts from the report

## Important limitation

This is a **session-based demo app** for Streamlit Cloud. It does not use a production database. New cases, notes, and alert changes stay available during the running session, but they are not guaranteed to persist across app restarts.

## Local run

```bash
cd '/Users/tzx/Documents/New project'
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy to Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Click `Create app`.
4. Select your GitHub repo and branch.
5. Set the main file path to `streamlit_app.py`.
6. Deploy.
7. Share the generated `streamlit.app` link with your professor.

## Recommended repo contents

Make sure these files are in the repo:

- `streamlit_app.py`
- `requirements.txt`
- `stats_hybrid.txt`
- `radar_hybrid.png`
- `costrisk_hybrid.png`
- `sensitivity_hybrid.png`

## Notes

- Streamlit Community Cloud is free, but apps can sleep after inactivity.
- When the app wakes up, the public link remains the same.
- This version is ideal for course demonstration and grading.
