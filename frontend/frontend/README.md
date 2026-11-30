# LiveStock frontend

The web app for the LiveStock farm-monitoring service: register animals, watch the
camera live, and review wildlife alerts.

## Run it

```bash
npm install        # first time only
cp .env.example .env   # Windows: copy .env.example .env
npm run dev        # http://localhost:5173
```

`VITE_API_URL` in `.env` points at the FastAPI service (default `http://127.0.0.1:8000`).
Start the service first, then open the app. The camera needs `localhost` or HTTPS.

```bash
npm run build      # production build in dist/
npm run preview    # serve the build locally
```

## Screens

| Route | What it does |
| --- | --- |
| `#/` | Overview: what needs attention, herd by species, recent animals |
| `#/animals` | Searchable, sortable registry; edit and delete |
| `#/animals/<ID>` | One animal: profile, sighting stats and history |
| `#/register` | Register from photos or from a video (frames grouped per animal) |
| `#/live` | Browser camera, detection boxes, brightness map, wildlife feed |
| `#/alerts` | Wildlife alerts by day with snapshots, 7-day chart, filters, CSV export, and delete (one alert or clear past detections) |

Light and dark themes follow the system and can be switched from the top bar.

## Service endpoints used

`GET /health`, `GET /animals/registered`, `PUT|DELETE /animals/registered/{id}`,
`POST /animals/photos/register`, `POST /animals/video/crops`, `POST /animals/register`,
`POST /live/frame`, `GET /history/alerts`, `DELETE /history/alerts/{id}` (optional), `GET /history/animals/{id}`,
`GET /wildlife-alerts/{file}`.

## Layout

```
src/
  App.jsx            shell, routing, theme
  services/api.js    all calls to the service
  lib/               router, shared data, formatting, helpers
  components/        sidebar, top bar, dialog, toasts, UI pieces
  pages/             one file per screen (+ its stylesheet)
```

No new packages were added compared with the previous frontend, so an existing
`node_modules` and `package-lock.json` keep working.

## Wildlife pop-up notifications

* The app checks `GET /history/alerts` every 5 seconds. When a new wildlife alert appears, a pop-up with the snapshot slides in on every screen, a short siren plays, and the tab title flashes while you are on another tab.
* While the camera is running in **Live view**, the pop-up fires instantly (before the alert is even saved), and the snapshot is attached once the service records it.
* The bell in the top bar keeps the history of alerts for this session, lets you switch the sound and **desktop notifications** on or off, and has a **Send a test alert** button.
* Desktop notifications use the browser Notification API: click the bell, switch on "Desktop notifications" and allow it in the browser prompt.
* Alerts that already existed when the app was opened never pop up; only new ones do.

## Deleting past detections

On the Alerts screen use the bin icon on a row/card, **Delete** inside a snapshot, or **Clear past detections** (older than 24 hours, older than 7 days, or everything).

The app calls `DELETE /history/alerts/{id}`. If your FastAPI service doesn't have that route yet (404/405), the alerts are hidden in this browser instead, so they still disappear from the app. Add the route to your backend to remove them for good.
