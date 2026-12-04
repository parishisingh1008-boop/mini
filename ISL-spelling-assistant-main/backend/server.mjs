
import express from 'express';
import { MongoClient } from 'mongodb';
import {
  readFile,
  writeFile,
  mkdir,
  rename
} from 'node:fs/promises';
import { randomUUID } from 'node:crypto';

import { suggestions } from '../shared/core.mjs';

const app = express();

app.use(express.json({ limit: '6mb' }));

// --------------------------------------------------
// STORAGE CONFIGURATION
// --------------------------------------------------

try {
  process.loadEnvFile(new URL('../.env', import.meta.url));
} catch (e) {
  if (e.code !== 'ENOENT') throw e;
}

const mode = process.env.STORAGE || 'json';
const mongoDbName = process.env.MONGO_DB || 'isl_spelling';

let db;
let client;

let local = {
  vocabulary: [],
  history: [],
  practice: [],
  transmissions: []
};

await mkdir('data', { recursive: true });

// MongoDB connection
if (mode === 'mongo') {
  client = new MongoClient(
    process.env.MONGO_URI || 'mongodb://127.0.0.1:27017',
    {
      serverSelectionTimeoutMS: 5000,
      maxIdleTimeMS: 30000,
      socketTimeoutMS: 20000,
      retryReads: true,
      retryWrites: true
    }
  );

  await client.connect();

  db = client.db(mongoDbName);

  await db.collection('vocabulary').createIndex(
    { word: 1 },
    { unique: true }
  );

  console.log('MongoDB connected.');
} else {
  try {
    local = JSON.parse(
      await readFile('data/demo.json', 'utf8')
    );
  } catch (e) {
    if (e.code !== 'ENOENT') throw e;
  }

  console.log('Using local JSON storage.');
}

// --------------------------------------------------
// LOCAL STORAGE QUEUE
// --------------------------------------------------

const mongoRetryCodes = new Set([
  'ECONNRESET',
  'ETIMEDOUT',
  'EPIPE',
  'UND_ERR_SOCKET'
]);

async function withMongoRetry(fn) {
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      return await fn();
    } catch (e) {
      const code = e?.code || e?.cause?.code;
      const isTransient =
        e?.name === 'MongoNetworkError' ||
        mongoRetryCodes.has(code) ||
        /ECONNRESET|socket|connection/i.test(e?.message || '');

      if (attempt === 0 && isTransient) {
        continue;
      }

      throw e;
    }
  }
}

let queue = Promise.resolve();

function mutate(fn) {
  const task = queue.then(async () => {
    const result = await withMongoRetry(fn);

    if (!db) {
      await writeFile(
        'data/demo.tmp',
        JSON.stringify(local, null, 2)
      );

      await rename(
        'data/demo.tmp',
        'data/demo.json'
      );
    }

    return result;
  });

  queue = task.catch(() => {});

  return task;
}

// --------------------------------------------------
// DATABASE LIST FUNCTION
// --------------------------------------------------

const list = async collection => {
  if (db) {
    return withMongoRetry(() =>
      db.collection(collection)
        .find({}, { projection: { _id: 0 } })
        .sort({ createdAt: -1 })
        .limit(500)
        .toArray()
    );
  }

  return [...local[collection]]
    .reverse()
    .slice(0, 500);
};

// --------------------------------------------------
// DEFAULT VOCABULARY
// --------------------------------------------------

const words = `
COVID HELLO HELP HOSPITAL INDIA INDIAN
LANGUAGE SIGN SCHOOL COLLEGE COMPUTER
SCIENCE STUDENT PROJECT THANKS THANK YOU
PLEASE WATER FOOD DOCTOR EMERGENCY
FAMILY FRIEND GOOD MORNING NAME WORLD
WELCOME ACCESSIBLE SPELL SPELLING TEST
BOOK LETTER LEARN
`.trim().split(/\s+/);

// --------------------------------------------------
// MACHINE LEARNING SERVICE
// --------------------------------------------------

const mlUrls = process.env.ML_URL
  ? [process.env.ML_URL.replace(/\/+$/, '')]
  : ['http://127.0.0.1:8000', 'http://[::1]:8000'];

let activeMlUrl = mlUrls[0];
let lastHealthError = null;

function formatFetchError(err) {
  const code = err?.cause?.code || err?.code;
  const detail = err?.cause?.message || err?.message || 'Request failed';
  return code && !detail.includes(code) ? `${detail} (${code})` : detail;
}

async function fetchML(baseUrl, path, body) {
  const headers = {
    'Content-Type': 'application/json'
  };

  if (path === '/health') {
    headers.Connection = 'close';
  }

  const r = await fetch(baseUrl + path, {
    method: body ? 'POST' : 'GET',
    headers,
    body: body ? JSON.stringify(body) : undefined,
    // Training needs more time than frame capture.
    signal: AbortSignal.timeout(
      path === '/train' ? 300000 : 20000
    )
  });

  const raw = await r.text();

  let j;

  try {
    j = JSON.parse(raw);
  } catch {
    throw new Error(
      raw || 'Invalid response from ML service'
    );
  }

  if (!r.ok) {
    const detail =
      j.detail ??
      j.error ??
      'ML service rejected the request';

    const message =
      typeof detail === 'string'
        ? detail
        : JSON.stringify(detail);

    const e = new Error(message);

    e.status = r.status;

    throw e;
  }

  return j;
}

async function callML(path, body) {
  const candidates = [
    activeMlUrl,
    ...mlUrls.filter(url => url !== activeMlUrl)
  ];
  const transientCodes = new Set([
    'UND_ERR_SOCKET',
    'ECONNRESET',
    'EPIPE'
  ]);

  let primaryError;

  for (const baseUrl of candidates) {
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const result = await fetchML(baseUrl, path, body);
        activeMlUrl = baseUrl;
        return result;
      } catch (e) {
        if (e.status) {
          throw e;
        }

        if (!primaryError) {
          primaryError = e;
        }
        const code = e?.cause?.code || e?.code;

        if (attempt === 0 && transientCodes.has(code)) {
          continue;
        }

        break;
      }
    }
  }

  const formatted = new Error(formatFetchError(primaryError));
  formatted.cause = primaryError?.cause || primaryError;
  throw formatted;
}

// --------------------------------------------------
// HEALTH CHECK
// --------------------------------------------------

app.get('/api/health', async (req, res, next) => {
  try {
    let recognition;

    try {
      recognition = await callML('/health');
      lastHealthError = null;
    } catch (e) {
      if (lastHealthError !== e.message) {
        console.error(
          `ML health check failed (${e.message}). Ensure FastAPI is running at ${activeMlUrl}.`
        );
        lastHealthError = e.message;
      }

      recognition = {
        available: false,
        model: false,
        error: e.message
      };
    }

    res.json({
      storage: mode,
      recognition
    });
  } catch (e) {
    next(e);
  }
});

// --------------------------------------------------
// WORD SUGGESTIONS
// --------------------------------------------------

app.get('/api/suggestions', async (req, res, next) => {
  try {
    const query = String(req.query.q || '')
      .slice(0, 64);

    const vocabulary = await list('vocabulary');

    res.json(
      suggestions(
        query,
        [
          ...words,
          ...vocabulary.map(x => x.word)
        ]
      )
    );
  } catch (e) {
    next(e);
  }
});

// --------------------------------------------------
// VOCABULARY, HISTORY AND PRACTICE APIs
// --------------------------------------------------

for (const collection of [
  'vocabulary',
  'history',
  'practice',
  'transmissions'
]) {

  // GET records
  app.get(
    '/api/' + collection,
    async (req, res, next) => {
      try {
        res.json(await list(collection));
      } catch (e) {
        next(e);
      }
    }
  );

  // POST records
  app.post(
    '/api/' + collection,
    async (req, res, next) => {
      try {
        const b = req.body || {};

        let doc = {
          id: randomUUID(),
          createdAt: new Date().toISOString()
        };

        if (collection === 'vocabulary') {
          const word = String(b.word || '')
            .trim()
            .toUpperCase();

          if (!/^[A-Z][A-Z ]{0,63}$/.test(word)) {
            return res.status(400).json({
              error: 'Use 1–64 English letters/spaces.'
            });
          }

          doc = {
            ...doc,
            word
          };
        }

        if (collection === 'history') {
          const text = String(b.text || '').trim();

          if (!text || text.length > 2000) {
            return res.status(400).json({
              error: 'Enter 1–2000 characters.'
            });
          }

          doc = {
            ...doc,
            text
          };
        }

        if (collection === 'practice') {
          if (
            !/^[A-Z]$/.test(b.target) ||
            !String(b.predicted || '')
          ) {
            return res.status(400).json({
              error: 'Target and prediction required'
            });
          }

          doc = {
            ...doc,
            target: b.target,
            predicted: String(b.predicted).slice(0, 64),
            correct: b.target === b.predicted
          };
        }

        if (collection === 'transmissions') {
          const word = String(b.word || '')
            .trim()
            .toUpperCase();

          if (!/^[A-Z]{1,32}$/.test(word)) {
            return res.status(400).json({
              error: 'Confirm a 1–32 letter word (A–Z).'
            });
          }

          if (b.confirmed !== true) {
            return res.status(400).json({
              error: 'Confirm the word before transmitting.'
            });
          }

          const rawFrames = Array.isArray(b.frames) ? b.frames : [];

          if (!rawFrames.length || rawFrames.length !== word.length) {
            return res.status(400).json({
              error: 'Capture one 180° masked frame per letter in order.'
            });
          }

          const frames = rawFrames.map((f, i) => ({
            index: i + 1,
            letter: word[i],
            rotated180: Boolean(f?.rotated180),
            maskedImage: String(f?.maskedImage || '')
          }));

          if (frames.some(f => !f.rotated180 || !f.maskedImage.startsWith('data:image/'))) {
            return res.status(400).json({
              error: 'All frames must be 180°-rotated images.'
            });
          }

          doc = {
            ...doc,
            word,
            confirmed: true,
            frames
          };
        }

        await mutate(async () => {
          if (db) {
            if (collection === 'vocabulary') {
              await db.collection(collection).updateOne(
                { word: doc.word },
                { $setOnInsert: doc },
                { upsert: true }
              );
            } else {
              await db.collection(collection).insertOne(doc);
            }
          } else {
            if (
              collection !== 'vocabulary' ||
              !local[collection].some(
                x => x.word === doc.word
              )
            ) {
              local[collection].push(doc);
            }
          }
        });

        res.status(201).json(doc);

      } catch (e) {
        next(e);
      }
    }
  );

  // DELETE records
  app.delete(
    '/api/' + collection + '/:id',
    async (req, res, next) => {
      try {
        await mutate(async () => {
          if (db) {
            await db.collection(collection).deleteOne({
              id: req.params.id
            });
          } else {
            local[collection] =
              local[collection].filter(
                x => x.id !== req.params.id
              );
          }
        });

        res.json({ ok: true });

      } catch (e) {
        next(e);
      }
    }
  );
}

// --------------------------------------------------
// MACHINE LEARNING ROUTES
// --------------------------------------------------

app.get('/api/dataset', async (req, res, next) => {
  try {
    const result = await callML('/dataset');
    res.json(result);
  } catch (e) {
    console.error('ML dataset error:', e.stack || e);
    next(e);
  }
});

for (const path of [
  'frame',
  'predict',
  'sample',
  'train',
  'mask'
]) {

  app.post(
    '/api/' + path,
    async (req, res, next) => {
      try {
        const result = await callML(
          '/' + path,
          req.body
        );

        res.json(result);

      } catch (e) {
        console.error(
          `ML ${path} error:`,
          e.stack || e
        );

        next(e);
      }
    }
  );
}

// --------------------------------------------------
// FRONTEND STATIC FILES
// --------------------------------------------------

app.use(express.static('dist'));

// --------------------------------------------------
// ERROR HANDLING
// --------------------------------------------------

app.use((err, req, res, next) => {
  console.error(
    'Backend error:',
    err.stack || err
  );

  res.status(err.status || 503).json({
    error: err.message || 'Unexpected backend error'
  });
});

// --------------------------------------------------
// START SERVER
// --------------------------------------------------

app.listen(3001, '127.0.0.1', () => {
  console.log(
    `API ready http://127.0.0.1:3001 (${mode} storage)`
  );
});
