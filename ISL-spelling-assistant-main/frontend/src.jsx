
import React, {useState, useEffect, useRef} from 'react';
import {createRoot} from 'react-dom/client';
import {Stabilizer} from '../shared/core.mjs';
import './style.css';

// API function with improved error handling
async function api(path, body, method) {
  const r = await fetch('/api/' + path, {
    method: method || (body ? 'POST' : 'GET'),
    headers: {'Content-Type': 'application/json'},
    body: body ? JSON.stringify(body) : undefined
  });

  const raw = await r.text();

  let j;
  try {
    j = JSON.parse(raw);
  } catch {
    throw new Error(raw || 'Invalid server response');
  }

  if (!r.ok) {
    const detail = j.error || j.detail || 'Request failed';

    throw new Error(
      typeof detail === 'string'
        ? detail
        : JSON.stringify(detail)
    );
  }

  return j;
}

function App() {
  const [tab, setTab] = useState('Studio');
  const [text, setText] = useState('');
  const [undo, setUndo] = useState([]);
  const [status, setStatus] = useState(null);
  const [message, setMessage] = useState(
    'Ready. Try the keyboard demo, or connect your camera.'
  );
  const [error, setError] = useState(false);
  const [running, setRunning] = useState(false);
  const [pred, setPred] = useState({});
  const [threshold, setThreshold] = useState(.8);
  const [choices, setChoices] = useState([]);
  const [vocab, setVocab] = useState([]);
  const [history, setHistory] = useState([]);
  const [practice, setPractice] = useState([]);
  const [word, setWord] = useState('');
  const [target, setTarget] = useState('A');
  const [label, setLabel] = useState('A');
  const [session, setSession] = useState('signer1-session1');
  const [variant, setVariant] = useState('ordinary');
  const [palmDirection, setPalmDirection] = useState('');
  const [fingerPosition, setFingerPosition] = useState('');
  const [twoHandContact, setTwoHandContact] = useState('');
  const [samples, setSamples] = useState(0);
  const [seqLen, setSeqLen] = useState(0);
  const [report, setReport] = useState(null);
  const [busy, setBusy] = useState(false);
  const [maskWord, setMaskWord] = useState('BELL');
  const [maskConfirmed, setMaskConfirmed] = useState(false);
  const [maskedFrames, setMaskedFrames] = useState([]);
  const [transmissions, setTransmissions] = useState([]);

  const video = useRef();
  const canvas = useRef();
  const stream = useRef();
  const timer = useRef();
  const gate = useRef(new Stabilizer());
  const latest = useRef({});
  const live = useRef(false);
  const prefs = useRef({threshold, tab});
  const sequence = useRef([]);
  const missedFrames = useRef(0);

  prefs.current = {threshold, tab};

  const notify = (m, e = false) => {
    setMessage(m);
    setError(e);
  };

  const safe = async fn => {
    try {
      return await fn();
    } catch (e) {
      console.error('Application error:', e);
      notify(e?.message || String(e), true);
    }
  };

  async function refresh() {
    const [h, v, hi, p, tr] = await Promise.all([
      api('health'),
      api('vocabulary'),
      api('history'),
      api('practice'),
      api('transmissions')
    ]);

    setStatus(h);
    setVocab(v);
    setHistory(hi);
    setPractice(p);
    setTransmissions(tr);
  }

  useEffect(() => {
    safe(refresh);
    return stop;
  }, []);

  useEffect(() => {
    if (!status || status.recognition?.available) return;
    const t = setInterval(() => {
      api('health').then(setStatus).catch(() => {});
    }, 3000);
    return () => clearInterval(t);
  }, [status?.recognition?.available]);

  const current = text.trimEnd().split(/\s+/).pop() || '';

  useEffect(() => {
    let active = true;

    const t = setTimeout(() => {
      api('suggestions?q=' + encodeURIComponent(current))
        .then(x => active && setChoices(x))
        .catch(() => {});
    }, 180);

    return () => {
      active = false;
      clearTimeout(t);
    };
  }, [current, vocab]);

  function edit(next) {
    setText(old => {
      setUndo(u => [...u.slice(-49), old]);
      return typeof next === 'function' ? next(old) : next;
    });
  }

  function insert(letter) {
    edit(old => old + letter);
    notify(
      'Accepted ' +
        letter +
        '. Sign the next letter, or release hands to repeat.'
    );
  }

  function stop() {
    live.current = false;
    clearTimeout(timer.current);

    stream.current?.getTracks().forEach(t => t.stop());
    stream.current = null;

    setRunning(false);
    gate.current.reset();
    latest.current = {};
    sequence.current = [];
    missedFrames.current = 0;
    setSeqLen(0);
    setPred({});
  }

  async function start() {
    await safe(async () => {
      stop();

      if (!navigator.mediaDevices) {
        throw Error('Camera requires localhost and a supported browser.');
      }

      stream.current = await navigator.mediaDevices.getUserMedia({
        video: {width: 640, height: 480},
        audio: false
      });

      video.current.srcObject = stream.current;
      await video.current.play();
await new Promise(resolve => {
  if (video.current.readyState >= 2) {
    resolve();
  } else {
    video.current.onloadeddata = resolve;
  }
});

console.log(
  'Camera dimensions:',
  video.current.videoWidth,
  video.current.videoHeight
);
      live.current = true;
      setRunning(true);

      notify('Camera on. Keep your hands inside the frame.');

      tick();
    });
  }

  // LSTM: collect 30 consecutive landmark frames.
  

async function tick() {
  if (!live.current) return;
  const startedAt = performance.now();

  try {
    const c = canvas.current;

    if (
      !video.current ||
      video.current.readyState < 2 ||
      video.current.videoWidth === 0
    ) {
      timer.current = setTimeout(tick, 100);
      return;
    }

    c.width = 640;
    c.height = 480;

    c.getContext('2d').drawImage(
      video.current,
      0,
      0,
      640,
      480
    );

    const p = await api('frame', {
      image: c.toDataURL('image/jpeg', 0.7)
    });

    if (!live.current) return;

    latest.current = p;

    const hasFeatures =
      Array.isArray(p.features) &&
      p.features.length === 128;

    if (hasFeatures) {
      missedFrames.current = 0;
      sequence.current = [
        ...sequence.current,
        p.features
      ].slice(-30);
    } else {
      missedFrames.current += 1;

      // Only reset the buffer after 5 consecutive missed frames
      // (tolerates momentary occlusion / detection dropout).
      if (missedFrames.current >= 5) {
        sequence.current = [];
        missedFrames.current = 0;
      }

      if (p.model) {
        gate.current.update(
          null,
          0,
          performance.now(),
          prefs.current.threshold
        );
      }
    }

    setSeqLen(sequence.current.length);

    if (!p.hands?.length || sequence.current.length < 30) {
      gate.current.update(
        null,
        0,
        performance.now(),
        prefs.current.threshold
      );
    }

    // Recognition only after a trained model is available.
    if (p.model && p.hands?.length && sequence.current.length === 30) {
      const prediction = await api('predict', {
        sequence: [...sequence.current]
      });

      if (!live.current) return;

      setPred({ ...p, ...prediction });

      const accepted = gate.current.update(
        prediction.label,
        prediction.confidence,
        performance.now(),
        prefs.current.threshold
      );

      if (accepted && prefs.current.tab === 'Studio') {
        insert(accepted);
      }
    } else if (!p.model || sequence.current.length < 30) {
      setPred(p);
    }

  } catch (e) {
    console.error('Frame error:', e);
    notify(e?.message || String(e), true);
    stop();
    return;
  }

  if (!live.current) return;
  const elapsed = performance.now() - startedAt;
  timer.current = setTimeout(tick, Math.max(15, 65 - elapsed));
}



  // Save one 30-frame sequence instead of one individual frame.
  async function saveSample() {
    await safe(async () => {
      if (!running) {
        throw Error('Start the camera first.');
      }

      if (sequence.current.length !== 30) {
        throw Error('Wait until 30 valid frames are collected.');
      }

      if (!label.trim()) {
        throw Error('Enter a gesture label.');
      }

      if (!session.trim()) {
        throw Error('Enter a signer/session ID.');
      }

      await api('sample', {
        sequence: [...sequence.current],
        label: label.toUpperCase().trim(),
        session: session.trim(),
        variant,
        palmDirection: palmDirection.trim(),
        fingerPosition: fingerPosition.trim(),
        twoHandContact: twoHandContact.trim()
      });

      setSamples(n => n + 1);

      // Clear the buffer so the next capture is a fresh sequence.
      sequence.current = [];
      missedFrames.current = 0;
      setSeqLen(0);

      notify('30-frame LSTM gesture sequence saved. Collect the next sequence.');
    });
  }

  async function train() {
    setBusy(true);

    await safe(async () => {
      const r = await api('train', {});
      setReport(r);
      await refresh();
      notify('LSTM model trained and loaded. See measured results below.');
    });

    setBusy(false);
  }

  async function captureMaskedFrame() {
    await safe(async () => {
      if (!maskConfirmed || !maskWord) {
        throw Error('Confirm the word first.');
      }

      if (!running) {
        throw Error('Start the camera first.');
      }

      if (maskedFrames.length >= maskWord.length) {
        throw Error('All letters already captured. Transmit or reset.');
      }

      const v = video.current;
      const c = canvas.current;
      c.width = 480;
      c.height = 360;
      c.getContext('2d').drawImage(v, 0, 0, 480, 360);
      const image = c.toDataURL('image/jpeg', 0.72);

      const res = await api('mask', { image });
      const idx = maskedFrames.length;

      setMaskedFrames(prev => [
        ...prev,
        {
          index: idx + 1,
          letter: maskWord[idx],
          rotated180: Boolean(res.rotated180),
          maskedImage: res.maskedImage
        }
      ]);

      notify(`Frame ${idx + 1}/${maskWord.length} (${maskWord[idx]}) rotated 180° and queued.`);
    });
  }

  async function transmitMasked() {
    await safe(async () => {
      if (!maskConfirmed || maskedFrames.length !== maskWord.length) {
        throw Error('Capture a 180° masked frame for every letter first.');
      }

      await api('transmissions', {
        word: maskWord,
        confirmed: true,
        frames: maskedFrames
      });

      setMaskedFrames([]);
      setMaskConfirmed(false);
      await refresh();
      notify(`Transmitted ${maskWord} (${maskWord.length} masked frames in order).`);
    });
  }

  async function addWord(value = word) {
    await safe(async () => {
      await api('vocabulary', {word: value});
      setWord('');
      await refresh();
      notify('Word added to your vocabulary.');
    });
  }

  function speak() {
    if (!('speechSynthesis' in window)) {
      return notify('Speech playback is unavailable in this browser.', true);
    }

    speechSynthesis.cancel();

    const u = new SpeechSynthesisUtterance(text);
    u.lang = 'en-IN';
    speechSynthesis.speak(u);
  }

  return (
    <div className="shell">
      <aside>
        <div className="brand">
          <span className="logo">S</span> SignScribe
        </div>

        <div className="eyebrow">ISL SPELLING ASSISTANT</div>

        <nav>
          {['Studio', 'Vocabulary', 'History', 'Practice', 'Training', 'Masking'].map((x, i) => (
            <button
              className={tab === x ? 'active' : ''}
              key={x}
              onClick={() => {
                gate.current.reset();
                setTab(x);
              }}
            >
              <span>{['◈', '▦', '◷', '◎', '⚙', '⇄'][i]}</span>
              {x}
            </button>
          ))}
        </nav>

        <div className="aside-note">
          <b>Feature 03</b>
          <p>From a single letter<br />to a world of words.</p>
          <small>Academic prototype · local workspace</small>
        </div>
      </aside>

      <main>
        <header>
          <div>
            <div className="eyebrow">
              COMMUNICATION, ONE LETTER AT A TIME
            </div>

            <h1>
              {tab === 'Studio'
                ? 'Your hands. Your words.'
                : tab === 'Training'
                ? 'Teach it your signs.'
                : tab === 'Masking'
                ? 'Digital masking baseline.'
                : tab === 'Practice'
                ? 'A little practice, every day.'
                : tab === 'Vocabulary'
                ? 'Words that matter to you.'
                : 'Pick up where you left off.'}
            </h1>

            <p className="muted">
              Indian Sign Language · Fingerspelling & personalized vocabulary
            </p>
          </div>

          <span className="pill">
            {status?.recognition?.model ? 'Model ready' : 'Model not trained'}
          </span>
        </header>

        <div className={'notice ' + (error ? 'error' : '')} role="status">
          {message}
        </div>

        <div className="system">
          <span>
            Storage: <b>{status?.storage === 'mongo' ? 'MongoDB' : status ? 'Local JSON demo' : 'Connecting…'}</b>
          </span>

          <span title={status?.recognition?.error || ''}>
            ML service: <b>{status?.recognition?.available ? 'Connected' : 'Offline'}</b>
          </span>

          <button onClick={() => safe(refresh)}>Refresh status</button>
        </div>

        <div className={['Studio', 'Practice', 'Training', 'Masking'].includes(tab) ? 'workspace' : 'hidden'}>
          <section className="card camera-card">
            <div className="card-head">
              <h2>Live capture</h2>
              <span className="pill">
                {running ? '● Camera live' : 'Camera off'}
              </span>
            </div>

            <div className="view">
              <video ref={video} muted playsInline />
              <canvas ref={canvas} hidden />

              {!running && (
                <div className="camera-placeholder">
                  <div className="hand">✋</div>
                  <h3>Make room for both hands</h3>
                  <p>
                    Use a plain background and even lighting.<br />
                    Your video is processed locally.
                  </p>
                </div>
              )}

              <div className="view-label">ISL · TWO-HAND LANDMARKS</div>
            </div>

            <div className="row">
              <button className="primary" onClick={running ? stop : start}>
                {running ? 'Stop camera' : 'Start camera'}
              </button>

              <span className="muted">640 × 480 · no video saved</span>
            </div>

            <div className="prediction">
              <div>
                <small>CURRENT PREDICTION</small>
                <strong>{pred.label || '—'}</strong>
              </div>

              <div>
                <b>{Math.round((pred.confidence || 0) * 100)}%</b>
                <progress value={pred.confidence || 0} max="1" />
                <small>
                  {pred.model
                    ? (running && seqLen < 30
                        ? `Collecting frames (${seqLen}/30)…`
                        : 'LSTM sequence prediction')
                    : 'Collect sequences, then train an LSTM model'}
                </small>
              </div>
            </div>

            <label className="slider">
              Acceptance threshold <b>{Math.round(threshold * 100)}%</b>
              <input
                aria-label="Acceptance threshold"
                type="range"
                min=".5"
                max=".99"
                step=".01"
                value={threshold}
                onChange={e => setThreshold(+e.target.value)}
              />
            </label>

            <p className="hint">
              Hold each sign for 0.7 seconds to accept it. Move smoothly to the
              next sign for continuous fingerspelling, or release both hands for
              at least 0.35 seconds to repeat the same letter.
            </p>

            {pred.label && pred.confidence < threshold && (
              <button onClick={() => {
                insert(pred.label);
                gate.current.lock(pred.label);
              }}>
                Confirm uncertain “{pred.label}”
              </button>
            )}
          </section>

          <section className={'card ' + (tab === 'Studio' ? '' : 'hidden')}>
            <div className="card-head">
              <h2>Compose your message</h2>
              <span className="step">01 → ABC → WORDS</span>
            </div>

            <label htmlFor="message">Recognized text · edit any letter</label>

            <textarea
              id="message"
              value={text}
              placeholder="Your words appear here…"
              maxLength={2000}
              onChange={e => edit(e.target.value)}
            />

            <div className="row wrap">
              <button onClick={() => edit(t => t + ' ')}>Space</button>
              <button onClick={() => edit(t => t.slice(0, -1))}>⌫ Delete</button>

              <button
                disabled={!undo.length}
                onClick={() => {
                  setText(undo.at(-1));
                  setUndo(u => u.slice(0, -1));
                }}
              >
                Undo
              </button>

              <button onClick={() => edit('')}>Clear</button>
            </div>

            <h3>Spelling & completion</h3>
            <p className="hint">
              Dictionary suggestions for the last word. Tap to replace it.
            </p>

            <div className="suggestions">
              {choices.length
                ? choices.map(w => (
                    <button
                      key={w}
                      onClick={() => edit(t => t.replace(/\S+\s*$/, w + ' '))}
                    >
                      {w} ↗
                    </button>
                  ))
                : <span className="muted">Start spelling to see suggestions.</span>}
            </div>

            <div className="divider" />

            <div className="row wrap">
              <button
                className="primary"
                disabled={!text.trim()}
                onClick={() => safe(async () => {
                  await api('history', {text});
                  await refresh();
                  notify('Message saved to history.');
                })}
              >
                Save message
              </button>

              <button disabled={!text.trim()} onClick={speak}>▶ Speak</button>
              <button disabled={!current} onClick={() => addWord(current)}>＋ Save word</button>
            </div>

            <div className="demo">
              <h3>Keyboard demonstration</h3>
              <p className="hint">
                Manual input tests the assistant without a trained model.
                These buttons are not camera predictions.
              </p>

              <div className="alphabet">
                {'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('').map(a => (
                  <button key={a} onClick={() => insert(a)}>{a}</button>
                ))}
              </div>

              <button onClick={() => edit('COVID')}>
                Load C–O–V–I–D example
              </button>
            </div>
          </section>

          <section className={'card ' + (tab === 'Training' ? '' : 'hidden')}>
            <h2>Collect → train → recognize</h2>

            <p className="hint">
              Record authentic ISL gestures with an ISL practitioner.
              No pretrained ISL classifier is bundled.
            </p>

            <label>
              Alphabet or personal gesture label
              <input
                value={label}
                maxLength={64}
                onChange={e => setLabel(e.target.value.toUpperCase())}
              />
            </label>

            <label>
              Signer/session ID
              <input
                value={session}
                onChange={e => setSession(e.target.value)}
              />
            </label>

            <label>
              Gesture variant (Milestone 1)
              <select
                value={variant}
                onChange={e => setVariant(e.target.value)}
              >
                <option value="ordinary">Ordinary</option>
                <option value="reversed">Physically reversed</option>
              </select>
            </label>

            <label>
              Palm direction
              <input
                placeholder="e.g. Facing camera / Away / Inward"
                value={palmDirection}
                maxLength={120}
                onChange={e => setPalmDirection(e.target.value)}
              />
            </label>

            <label>
              Finger position
              <input
                placeholder="e.g. Index up, thumb out"
                value={fingerPosition}
                maxLength={120}
                onChange={e => setFingerPosition(e.target.value)}
              />
            </label>

            <label>
              Two-hand contact
              <input
                placeholder="e.g. Fingertips touching / Single hand"
                value={twoHandContact}
                maxLength={120}
                onChange={e => setTwoHandContact(e.target.value)}
              />
            </label>

            <p className="hint">
              Use a new ID for each independently recorded session.
              Record every label in at least five sessions.
            </p>

            <button
              className="primary"
              disabled={!running}
              onClick={saveSample}
            >
              Capture sequence ({seqLen}/30 frames · {samples} this visit)
            </button>

            <p className="hint">
              Each capture saves one sequence of 30 consecutive frames.
              Collect at least 30 separate sequences per label across
              multiple sessions. The 30 frames inside one sequence are
              not 30 separate training samples.
            </p>

            <button disabled={busy || running} onClick={train}>
              {busy ? 'Training…' : 'Train & evaluate LSTM model'}
            </button>

            <p className="hint">
              Stop camera before training. Training may take some time.
            </p>

            {report && (
              <>
                <h3>Held-out evaluation</h3>
                <p>
                  Test accuracy: {(report.test_accuracy * 100).toFixed(1)}%
                  {' · '}
                  {report.samples} sequences
                </p>

                <p>
                  Missing alphabet: {report.missing_alphabet.join(', ') || 'None'}
                </p>

                <pre>{JSON.stringify(report, null, 2)}</pre>
              </>
            )}
          </section>

          <section className={'card ' + (tab === 'Masking' ? '' : 'hidden')}>
            <h2>Digital masking (180° rotation)</h2>

            <p className="hint">
              Confirm the word, capture each letter in order rotated 180°, then transmit.
            </p>

            <label>
              Word to encode &amp; mask (A–Z)
              <div className="row">
                <input
                  value={maskWord}
                  disabled={maskConfirmed}
                  maxLength={32}
                  placeholder="e.g. BELL"
                  onChange={e =>
                    setMaskWord(e.target.value.toUpperCase().replace(/[^A-Z]/g, ''))
                  }
                />
                {!maskConfirmed ? (
                  <button
                    className="primary"
                    disabled={!maskWord}
                    onClick={() => {
                      setMaskedFrames([]);
                      setMaskConfirmed(true);
                      notify(`Confirmed "${maskWord}". Capture ${maskWord.length} frames in order.`);
                    }}
                  >
                    Confirm word
                  </button>
                ) : (
                  <button
                    onClick={() => {
                      setMaskConfirmed(false);
                      setMaskedFrames([]);
                    }}
                  >
                    Reset
                  </button>
                )}
              </div>
            </label>

            {maskConfirmed && (
              <>
                <p>
                  Progress: <b>{maskedFrames.length}</b> / {maskWord.length}
                  {maskedFrames.length < maskWord.length && (
                    <> · Next letter: <b>{maskWord[maskedFrames.length]}</b></>
                  )}
                </p>

                <div className="row wrap">
                  <button
                    className="primary"
                    disabled={!running || maskedFrames.length >= maskWord.length}
                    onClick={captureMaskedFrame}
                  >
                    Capture &amp; rotate 180° ({maskedFrames.length < maskWord.length
                      ? `${maskedFrames.length + 1}: ${maskWord[maskedFrames.length]}`
                      : 'Complete'})
                  </button>

                  <button
                    disabled={maskedFrames.length !== maskWord.length}
                    onClick={transmitMasked}
                  >
                    Transmit frames in order
                  </button>
                </div>

                {maskedFrames.length > 0 && (
                  <div className="mask-strip">
                    {maskedFrames.map(f => (
                      <div className="mask-tile" key={f.index}>
                        <img src={f.maskedImage} alt={`Frame ${f.index} (${f.letter})`} />
                        <span>{f.index} · {f.letter} (180°)</span>
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}

            <div className="divider" />
            <h3>Transmitted masked sequences ({transmissions.length})</h3>
            {transmissions.length === 0 ? (
              <p className="hint">No masked transmissions yet.</p>
            ) : (
              transmissions.map(t => (
                <div className="entry" key={t.id}>
                  <div>
                    <b>{t.word}</b> · {t.frames?.length || 0} frames (180°)
                    <div className="muted">
                      {new Date(t.createdAt).toLocaleString()}
                    </div>
                  </div>
                  <button
                    onClick={() =>
                      safe(async () => {
                        await api('transmissions/' + t.id, null, 'DELETE');
                        await refresh();
                      })
                    }
                  >
                    Delete
                  </button>
                </div>
              ))
            )}
          </section>
        </div>

        {tab === 'Vocabulary' && (
          <section className="card">
            <h2>Personal vocabulary</h2>
            <p>
              Saved words join the spelling dictionary immediately.
              To recognize a custom hand sign, record its label in Training
              and retrain.
            </p>

            <div className="row">
              <input
                aria-label="New word"
                placeholder="e.g. BMSIT"
                value={word}
                onChange={e => setWord(e.target.value.toUpperCase())}
              />

              <button className="primary" onClick={() => addWord()}>
                Add word
              </button>
            </div>

            {!vocab.length && <p className="empty">Your vocabulary is ready for its first word.</p>}

            {vocab.map(v => (
              <div className="entry" key={v.id}>
                <strong>{v.word}</strong>
                <div>
                  <button onClick={() => {
                    edit(v.word);
                    setTab('Studio');
                  }}>
                    Use
                  </button>

                  <button onClick={() => safe(async () => {
                    await api('vocabulary/' + v.id, null, 'DELETE');
                    await refresh();
                  })}>
                    Delete
                  </button>
                </div>
              </div>
            ))}
          </section>
        )}

        {tab === 'History' && (
          <section className="card">
            <h2>Saved messages</h2>

            {!history.length && (
              <p className="empty">
                Messages you save in the studio will appear here.
              </p>
            )}

            {history.map(h => (
              <div className="entry" key={h.id}>
                <div>
                  <strong>{h.text}</strong>
                  <p className="hint">{new Date(h.createdAt).toLocaleString()}</p>
                </div>

                <div>
                  <button onClick={() => {
                    edit(h.text);
                    setTab('Studio');
                  }}>
                    Restore
                  </button>

                  <button onClick={() => safe(async () => {
                    await api('history/' + h.id, null, 'DELETE');
                    await refresh();
                  })}>
                    Delete
                  </button>
                </div>
              </div>
            ))}
          </section>
        )}

        <footer>
          SignScribe · Feature 3 mini project
          <span>LSTM sequence-based experimental ISL recognition</span>
        </footer>
      </main>
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
