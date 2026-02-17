# Face Recognition API Using Node.JS

Node.js Express API that compares an uploaded face image with reference photos and returns a **match percentage**. Uses TensorFlow.js **WASM** backend (no native bindings), so it runs on Windows and other platforms without build tools.

## Setup

```bash
npm install
```

1. Put reference face images (JPEG/PNG/GIF/WebP) in `reference_faces/`.
2. Start the server: `npm start`

## API

### `POST /api/compare`

Upload one image; the server detects the face and compares it to all reference faces. Returns the best match percentage.

- **Content-Type:** `multipart/form-data`
- **Field name:** `image` (single file)
- **Allowed types:** JPEG, PNG, GIF, WebP (max 10MB by default)

**Example (curl):**

```bash
curl -X POST http://localhost:3000/api/compare -F "image=@/path/to/photo.jpg"
```

**Success response (200):**

```json
{
  "success": true,
  "matchPercentage": 87,
  "bestMatch": {
    "referenceImage": "person1.jpg",
    "distance": 0.42
  }
}
```

**No face in image (422):** `{ "success": false, "matchPercentage": 0, "error": "No face detected in the uploaded image." }`  
**No reference faces (503):** Add images to `reference_faces/` and restart.

### `GET /health`

Returns service health and reference face count.

## Configuration (env)

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | 3000 | Server port |
| `NODE_ENV` | development | `production` enables rate limiting and generic errors |
| `REFERENCE_FACES_DIR` | ./reference_faces | Directory of reference images |
| `MAX_FILE_SIZE_MB` | 10 | Max upload size (MB) |
| `RATE_LIMIT_MAX` | 30 | Max requests per window (production) |
| `FACE_MATCH_DISTANCE_THRESHOLD` | 0.6 | Lower = stricter match (0.5–0.6 typical) |

Copy `.env.example` to `.env` and adjust as needed.
