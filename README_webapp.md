# Anti-Fraud Judge Web App Prototype

This is a local English-language prototype of **Anti-Fraud Judge**, the dispute-triage copilot described in the project report. It turns the concept into a runnable web app with intake, storage, risk processing, routing, alerts, audit logging, and launch-analytics views.

## What the prototype does

- Accepts new dispute cases through a structured intake form
- Stores cases, alerts, and audit logs in a local SQLite database
- Processes each case with a demo risk engine inspired by the report logic
- Routes cases to `Approve`, `Request Info`, or `Escalate`
- Generates an evidence brief for analyst review
- Flags high-risk, high-value, and geolocation-anomaly alerts
- Displays a case queue, case detail pages, and an alert center
- Shows the existing hybrid launch analytics and charts inside the app

## Files

- `app.py`: Flask application
- `templates/`: HTML templates
- `static/styles.css`: UI styling
- `afj_demo.db`: auto-created local database
- `uploads/`: saved attachments
- `stats_hybrid.txt`, `radar_hybrid.png`, `costrisk_hybrid.png`, `sensitivity_hybrid.png`: reused analytics assets

## Run locally

```bash
cd '/Users/tzx/Documents/New project'
python3 app.py
```

Then open:

- [http://127.0.0.1:5001](http://127.0.0.1:5001)

If Flask is missing on another machine:

```bash
pip install flask
```

## Suggested demo flow

1. Open the dashboard to show queue metrics and launch calibration.
2. Create a new case in `New Case`.
3. Point out the generated routing recommendation, evidence brief, and alerts.
4. Open `Case Queue` to show persistent storage.
5. Open the case detail page and add an analyst note or update status.
6. Open `Launch Analytics` to connect the app back to the report and the hybrid model logic.

## API endpoints

- `GET /api/cases`
- `POST /api/cases`
- `GET /api/alerts`

## Important notes

- This is a **prototype**, not a production-grade banking workflow.
- The risk engine is a demo scoring layer designed to make the product tangible for presentation and grading.
- Final case decisions still sit with a human analyst, consistent with the project positioning.
