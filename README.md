# Head-tracked Three.js demo

A minimal browser-only demo that uses your laptop webcam, estimates head position from MediaPipe face landmarks, and shifts a Three.js camera so the object feels like it responds to your movement.

## Stack

- Vite + TypeScript
- Three.js
- MediaPipe Face Landmarker
- GitHub Pages deployment via GitHub Actions

## What it does

- Prompts for webcam access in the browser
- Tracks one face using browser-side inference
- Uses eye-center position and eye distance as a simple proxy for head X/Y/Z movement
- Moves the virtual camera around a 3D object
- Includes a recenter button and a sensitivity slider

## Run locally

```bash
npm install
npm run dev
```

Then open the local Vite URL in your browser.

## Production build

```bash
npm run build
npm run preview
```

## Deploy to GitHub Pages

1. Push this project to a GitHub repository.
2. In **Settings → Pages**, set **Source** to **GitHub Actions**.
3. Push to `main`.
4. The included workflow will build the app and publish `dist` to GitHub Pages.

The Vite `base` path is set automatically during GitHub Actions builds. For a normal project repo, it uses `/<repo-name>/`. For a user site repo like `username.github.io`, it uses `/`. You can still override it with a `BASE_PATH` environment variable if needed.

## Notes

- This is a first-pass head-position demo, not precise gaze tracking.
- The webcam feed is mirrored for the user, and the app starts with **Invert X** enabled to feel more natural.
- The app loads the MediaPipe WASM bundle from jsDelivr and the face landmark model from Google-hosted static assets.
- `getUserMedia` requires HTTPS or localhost, so production deployment should be served from GitHub Pages or another secure host.

## Likely next improvements

- Replace simple camera movement with a true off-axis projection / window effect.
- Add a face-mesh debug overlay.
- Use facial transformation matrices instead of only landmark-derived center/depth values.
- Move inference into a web worker if main-thread stutter becomes noticeable.
