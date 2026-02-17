/**
 * Face Recognition API - Production-ready Express server
 * POST /api/compare: upload one image, compare with reference faces, return match percentage.
 */

const fs = require('fs');
const path = require('path');
const os = require('os');

// WASM backend: no native bindings, works on Windows and everywhere (tfjs-node often fails on Windows)
const tf = require('@tensorflow/tfjs');
const wasm = require('@tensorflow/tfjs-backend-wasm');
const faceapi = require('@vladmandic/face-api/dist/face-api.node-wasm.js');
const image = require('@canvas/image');
const express = require('express');
const helmet = require('helmet');
const multer = require('multer');

// ---------------------------------------------------------------------------
// Configuration (env with defaults)
// ---------------------------------------------------------------------------
const PORT = Number(process.env.PORT);
const NODE_ENV = process.env.NODE_ENV;
const REFERENCE_FACES_DIR = process.env.REFERENCE_FACES_DIR;
const MAX_FILE_SIZE_MB = Number(process.env.MAX_FILE_SIZE_MB);
const MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024;
const FACE_MATCH_DISTANCE_THRESHOLD = Number(process.env.FACE_MATCH_DISTANCE_THRESHOLD);

// Allowed image MIME types and extensions
const ALLOWED_MIMES = ['image/jpeg', 'image/png', 'image/gif', 'image/webp'];
const ALLOWED_EXT = ['.jpg', '.jpeg', '.png', '.gif', '.webp'];

// ---------------------------------------------------------------------------
// Logging (production-safe: no PII in logs)
// ---------------------------------------------------------------------------
const log = {
  info: (msg, meta = {}) => console.log(JSON.stringify({ level: 'info', msg, ...meta, time: new Date().toISOString() })),
  warn: (msg, meta = {}) => console.warn(JSON.stringify({ level: 'warn', msg, ...meta, time: new Date().toISOString() })),
  error: (msg, meta = {}) => console.error(JSON.stringify({ level: 'error', msg, ...meta, time: new Date().toISOString() })),
};

// ---------------------------------------------------------------------------
// Face API state (models + reference descriptors)
// ---------------------------------------------------------------------------
let modelPath;
let optionsSSDMobileNet;
let labeledFaceDescriptors = [];
let faceApiReady = false;

function getModelPath() {
  if (modelPath) return modelPath;
  try {
    const p = require.resolve('@vladmandic/face-api/dist/face-api.node-wasm.js');
    modelPath = path.join(path.dirname(p), '..', 'model');
    return modelPath;
  } catch (e) {
    return path.join(__dirname, 'node_modules', '@vladmandic', 'face-api', 'model');
  }
}

async function initFaceAPI() {
  if (faceApiReady) return;
  const modelDir = getModelPath();
  if (!fs.existsSync(modelDir)) {
    throw new Error(`Face API model directory not found: ${modelDir}. Run: npm install`);
  }
  wasm.setWasmPaths('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/', true);
  await tf.setBackend('wasm');
  await tf.ready();
  await faceapi.nets.ssdMobilenetv1.loadFromDisk(modelDir);
  await faceapi.nets.faceLandmark68Net.loadFromDisk(modelDir);
  await faceapi.nets.faceRecognitionNet.loadFromDisk(modelDir);
  optionsSSDMobileNet = new faceapi.SsdMobilenetv1Options({ minConfidence: 0.5, maxResults: 10 });
  faceApiReady = true;
  log.info('Face API initialized', { modelPath: modelDir, backend: 'wasm' });
}

async function bufferToTensor(buffer) {
  const img = await image.imageFromBuffer(buffer);
  const imageData = image.getImageData(img);
  if (!imageData || !imageData.data) throw new Error('Failed to decode image');
  return tf.tidy(() => {
    const data = tf.tensor(Array.from(imageData.data), [img.height, img.width, 4], 'int32');
    const channels = tf.split(data, 4, 2);
    const rgb = tf.stack([channels[0], channels[1], channels[2]], 2);
    return tf.squeeze(rgb);
  });
}

async function getDescriptorsFromBuffer(buffer) {
  await initFaceAPI();
  const tensor = await bufferToTensor(buffer);
  try {
    const faces = await faceapi
      .detectAllFaces(tensor, optionsSSDMobileNet)
      .withFaceLandmarks()
      .withFaceDescriptors();
    return faces.map((f) => f.descriptor);
  } finally {
    tf.dispose(tensor);
  }
}

async function loadReferenceFaces() {
  labeledFaceDescriptors = [];
  if (!fs.existsSync(REFERENCE_FACES_DIR)) {
    fs.mkdirSync(REFERENCE_FACES_DIR, { recursive: true });
    log.warn('Reference faces directory created (empty). Add images to compare against.', { dir: REFERENCE_FACES_DIR });
    return;
  }
  await initFaceAPI();
  const files = fs.readdirSync(REFERENCE_FACES_DIR);
  for (const file of files) {
    const ext = path.extname(file).toLowerCase();
    if (!ALLOWED_EXT.includes(ext)) continue;
    const filePath = path.join(REFERENCE_FACES_DIR, file);
    if (!fs.statSync(filePath).isFile()) continue;
    try {
      const buffer = fs.readFileSync(filePath);
      const descriptors = await getDescriptorsFromBuffer(buffer);
      for (const descriptor of descriptors) {
        labeledFaceDescriptors.push(new faceapi.LabeledFaceDescriptors(file, [descriptor]));
      }
    } catch (err) {
      log.warn('Skipped reference image', { file, error: err.message });
    }
  }
  log.info('Reference faces loaded', { count: labeledFaceDescriptors.length, dir: REFERENCE_FACES_DIR });
}

/**
 * Convert euclidean distance to match percentage (0–100).
 * distance 0 => 100%; distance >= threshold => 0%.
 */
function distanceToMatchPercentage(distance) {
  if (distance <= 0) return 100;
  const t = FACE_MATCH_DISTANCE_THRESHOLD;
  const p = (1 - distance / t) * 100;
  return Math.max(0, Math.min(100, Math.round(p)));
}

// ---------------------------------------------------------------------------
// Multer: in-memory upload, single file, size and type validation
// ---------------------------------------------------------------------------
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_FILE_SIZE_BYTES },
  fileFilter: (req, file, cb) => {
    if (!file || !file.mimetype) {
      return cb(new Error('No file or mimetype'));
    }
    if (!ALLOWED_MIMES.includes(file.mimetype)) {
      return cb(new Error(`Invalid file type. Allowed: ${ALLOWED_MIMES.join(', ')}`));
    }
    cb(null, true);
  },
});

// ---------------------------------------------------------------------------
// Express app
// ---------------------------------------------------------------------------
const app = express();

app.use(helmet());
app.use(express.json({ limit: '1mb' }));

// Health check (no rate limit)
app.get('/health', (req, res) => {
  res.json({
    ok: true,
    faceApiReady,
    referenceFacesCount: labeledFaceDescriptors.length,
    uptime: process.uptime(),
  });
});

/**
 * POST /api/compare
 * Body: multipart/form-data, field name "image" (single file).
 * Response: { success, matchPercentage, bestMatch?, message? }
 * curl --location 'http://localhost:3000/api/compare' \
--form 'image=@"/path/to/file"'
 */
app.post('/api/compare', upload.single('image'), async (req, res) => {
  try {
    if (!req.file || !req.file.buffer) {
      return res.status(400).json({
        success: false,
        error: 'No image provided. Use multipart/form-data with field name "image".',
      });
    }

    const descriptors = await getDescriptorsFromBuffer(req.file.buffer);
    if (!descriptors.length) {
      return res.status(422).json({
        success: false,
        matchPercentage: 0,
        error: 'No face detected in the uploaded image.',
      });
    }

    if (labeledFaceDescriptors.length === 0) {
      return res.status(503).json({
        success: false,
        matchPercentage: 0,
        error: 'No reference faces configured. Add images to the reference_faces directory and restart.',
      });
    }

    const matcher = new faceapi.FaceMatcher(labeledFaceDescriptors, FACE_MATCH_DISTANCE_THRESHOLD);
    let bestMatch = null;
    let bestPercentage = 0;

    for (const descriptor of descriptors) {
      const match = matcher.findBestMatch(descriptor);
      const percentage = distanceToMatchPercentage(match.distance);
      if (percentage > bestPercentage) {
        bestPercentage = percentage;
        bestMatch = { label: match.label, distance: match.distance };
      }
    }

    res.json({
      success: true,
      matchPercentage: Math.min(100, bestPercentage),
      bestMatch: bestMatch ? {
        referenceImage: bestMatch.label,
        distance: Math.round(bestMatch.distance * 1000) / 1000,
      } : undefined,
    });
  } catch (err) {
    log.error('Compare failed', { error: err.message });
    res.status(500).json({
      success: false,
      error: NODE_ENV === 'production' ? 'Face comparison failed.' : err.message,
    });
  }
});

// 404
app.use((req, res) => {
  res.status(404).json({ success: false, error: 'Not found' });
});

// Central error handler (e.g. multer errors)
app.use((err, req, res, next) => {
  if (err.code === 'LIMIT_FILE_SIZE') {
    return res.status(413).json({
      success: false,
      error: `File too large. Maximum size: ${MAX_FILE_SIZE_MB}MB.`,
    });
  }
  if (err instanceof multer.MulterError) {
    return res.status(400).json({ success: false, error: err.message });
  }
  log.error('Unhandled error', { error: err.message });
  res.status(500).json({
    success: false,
    error: NODE_ENV === 'production' ? 'Internal server error.' : err.message,
  });
});

// ---------------------------------------------------------------------------
// Start server and graceful shutdown
// ---------------------------------------------------------------------------
let server;

async function start() {
  await loadReferenceFaces();
  server = app.listen(PORT, () => {
    log.info('Server listening', { port: PORT, host: os.hostname(), nodeEnv: NODE_ENV });
  });
}

function shutdown(signal) {
  log.info('Shutdown signal received', { signal });
  if (server) {
    server.close(() => {
      log.info('Server closed');
      process.exit(0);
    });
    setTimeout(() => process.exit(1), 10000);
  } else {
    process.exit(0);
  }
}

process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('SIGINT', () => shutdown('SIGINT'));

start().catch((err) => {
  log.error('Startup failed', { error: err.message, stack: err.stack });
  process.exit(1);
});
