
'use client';

import { useState } from 'react';
import {
  ArrowLeft,
  CheckCircle2,
  FileUp,
  LogOut,
  RefreshCw,
  ShieldCheck,
  TrainFront,
  XCircle
} from 'lucide-react';

const API = (
  process.env.NEXT_PUBLIC_ADMIN_API_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  'http://localhost:8000'
).replace(/\/$/, '');

type Dataset = {
  id: string;
  filename: string;
  status: string;
  row_count: number;
  date_from: string | null;
  date_to: string | null;
  uploaded_by?: string;
  created_at: string;
};

async function readResponse(response: Response) {
  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(
      data.detail || `Request failed (${response.status})`
    );
  }

  return data;
}

export default function AdminPage() {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [auth, setAuth] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [timetableFile, setTimetableFile] = useState<File | null>(null);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');

  async function loadPending(token = auth) {
    if (!token) return;

    setBusy(true);
    setError('');

    try {
      const response = await fetch(
        `${API}/api/admin/datasets/pending`,
        {
          headers: {
            Authorization: `Basic ${token}`
          },
          cache: 'no-store'
        }
      );

      const data = await readResponse(response);
      setDatasets(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Could not load pending datasets.'
      );
    } finally {
      setBusy(false);
    }
  }

  async function login(e: React.FormEvent) {
    e.preventDefault();

    setBusy(true);
    setError('');
    setMessage('');

    const token = btoa(`${username}:${password}`);

    try {
      const response = await fetch(
        `${API}/api/admin/datasets/pending`,
        {
          headers: {
            Authorization: `Basic ${token}`
          },
          cache: 'no-store'
        }
      );

      const data = await readResponse(response);

      setAuth(token);
      setDatasets(data);
      setMessage('Admin login successful.');
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Login failed.'
      );
    } finally {
      setBusy(false);
    }
  }

  async function uploadDataset(e: React.FormEvent) {
    e.preventDefault();

    if (!file || !auth) return;

    setBusy(true);
    setError('');
    setMessage('');

    try {
      const body = new FormData();
      body.append('file', file);

      const response = await fetch(
        `${API}/api/admin/datasets/upload`,
        {
          method: 'POST',
          headers: {
            Authorization: `Basic ${auth}`
          },
          body
        }
      );

      const data = await readResponse(response);

      setMessage(
        data.message || 'Dataset uploaded and waiting for approval.'
      );

      setFile(null);

      const picker = document.getElementById(
        'dataset-file'
      ) as HTMLInputElement | null;

      if (picker) picker.value = '';

      await loadPending(auth);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Upload failed.'
      );
    } finally {
      setBusy(false);
    }
  }

  async function uploadTimetable(e: React.FormEvent) {
    e.preventDefault();

    if (!timetableFile || !auth) return;

    setBusy(true);
    setError('');
    setMessage('');

    try {
      const body = new FormData();
      body.append('file', timetableFile);

      const response = await fetch(
        `${API}/api/admin/timetables/upload`,
        {
          method: 'POST',
          headers: {
            Authorization: `Basic ${auth}`
          },
          body
        }
      );

      const data = await readResponse(response);

      setMessage(
        `${data.message} ${data.trains} trains and ${data.rows} stops uploaded.`
      );

      setTimetableFile(null);

      const picker = document.getElementById(
        'timetable-file'
      ) as HTMLInputElement | null;

      if (picker) picker.value = '';
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Timetable upload failed.'
      );
    } finally {
      setBusy(false);
    }
  }

  async function reviewDataset(
    id: string,
    action: 'approve' | 'reject'
  ) {
    if (!auth) return;

    setBusy(true);
    setError('');
    setMessage('');

    try {
      const response = await fetch(
        `${API}/api/admin/datasets/${id}/${action}`,
        {
          method: 'POST',
          headers: {
            Authorization: `Basic ${auth}`
          }
        }
      );

      const data = await readResponse(response);

      setMessage(
        data.message || `Dataset ${action}d successfully.`
      );

      await loadPending(auth);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : `Could not ${action} dataset.`
      );
    } finally {
      setBusy(false);
    }
  }

  function logout() {
    setAuth('');
    setUsername('');
    setPassword('');
    setFile(null);
    setTimetableFile(null);
    setDatasets([]);
    setMessage('');
    setError('');
  }

  const fieldStyle: React.CSSProperties = {
    display: 'block',
    width: '100%',
    boxSizing: 'border-box',
    marginTop: 7,
    marginBottom: 18,
    padding: '12px 14px',
    border: '1px solid #d6dce5',
    borderRadius: 9,
    fontSize: 15,
    background: '#fff'
  };

  return (
    <main className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brandmark">
            <TrainFront size={23} />
          </div>
          <div>
            <b>RailPulse</b>
            <small>RAILWAY INTELLIGENCE</small>
          </div>
        </div>

        <div className="navlabel">WORKSPACE</div>

        <a className="navitem" href="/">
          <ArrowLeft size={18} />
          Check Your Train
        </a>

        <div className="navitem active">
          <ShieldCheck size={18} />
          Admin
        </div>

        <div className="sidebottom">
          <div className="status">
            <span className="pulse" />
            Private admin area
          </div>
          <div className="sidefoot">
            Dataset upload and review
            <br />
            RailPulse administration
          </div>
        </div>
      </aside>

      <section className="main">
        <header className="topbar">
          <div className="crumb">
            RailPulse <span>/</span> Admin
          </div>

          {auth && (
            <button
              className="iconbtn"
              onClick={logout}
              aria-label="Log out"
            >
              <LogOut size={18} />
            </button>
          )}
        </header>

        <div className="content">
          <div className="eyebrow">DATASET MANAGEMENT</div>
          <h1>Admin portal</h1>
          <p className="subtitle">
            Manage historical datasets and train timetables separately.
          </p>

          {!auth ? (
            <form
              className="panel"
              onSubmit={login}
              style={{
                maxWidth: 460,
                width: '100%',
                boxSizing: 'border-box',
                padding: 28
              }}
            >
              <div className="eyebrow">SECURE ACCESS</div>
              <h2 style={{ marginBottom: 24 }}>Admin login</h2>

              <div style={{ width: '100%' }}>
                <label
                  htmlFor="admin-username"
                  style={{ display: 'block', fontWeight: 600 }}
                >
                  Username
                </label>

                <input
                  id="admin-username"
                  type="text"
                  value={username}
                  onChange={e => setUsername(e.target.value)}
                  autoComplete="username"
                  placeholder="Enter admin username"
                  required
                  style={fieldStyle}
                />
              </div>

              <div style={{ width: '100%' }}>
                <label
                  htmlFor="admin-password"
                  style={{ display: 'block', fontWeight: 600 }}
                >
                  Password
                </label>

                <input
                  id="admin-password"
                  type="password"
                  value={password}
                  onChange={e => setPassword(e.target.value)}
                  autoComplete="current-password"
                  placeholder="Enter admin password"
                  required
                  style={fieldStyle}
                />
              </div>

              <button
                className="primary"
                type="submit"
                disabled={busy}
                style={{
                  marginTop: 4,
                  minWidth: 130
                }}
              >
                {busy ? 'Signing in…' : 'Sign in'}
                <ShieldCheck size={16} />
              </button>

              <p className="fineprint" style={{ marginTop: 18 }}>
                Authorized administrator access only.
              </p>
            </form>
          ) : (
            <>
              <div className="panel">
                <div className="paneltop">
                  <div>
                    <div className="eyebrow">TRAIN SCHEDULES</div>
                    <h2>Upload timetable</h2>
                    <p>
                      Upload train routes and scheduled station timings
                      separately from historical datasets.
                    </p>
                  </div>

                  <div className="roundicon">
                    <TrainFront />
                  </div>
                </div>

                <form onSubmit={uploadTimetable}>
                  <input
                    id="timetable-file"
                    type="file"
                    accept=".csv"
                    onChange={e =>
                      setTimetableFile(e.target.files?.[0] || null)
                    }
                    required
                  />

                  <p className="fineprint">
                    CSV only. Maximum file size: 50 MB.
                  </p>

                  <button
                    className="primary"
                    type="submit"
                    disabled={busy || !timetableFile}
                  >
                    {busy ? 'Please wait…' : 'Upload timetable'}
                    <FileUp size={16} />
                  </button>
                </form>
              </div>

              <div className="panel" style={{ marginTop: 20 }}>
                <div className="paneltop">
                  <div>
                    <div className="eyebrow">NEW DATASET</div>
                    <h2>Upload CSV or Parquet</h2>
                    <p>
                      Files are stored privately and enter the pending
                      review queue.
                    </p>
                  </div>

                  <div className="roundicon">
                    <FileUp />
                  </div>
                </div>

                <form onSubmit={uploadDataset}>
                  <input
                    id="dataset-file"
                    type="file"
                    accept=".csv,.parquet"
                    onChange={e =>
                      setFile(e.target.files?.[0] || null)
                    }
                    required
                  />

                  <p className="fineprint">
                    Maximum file size: 50 MB. The dataset must contain
                    the required RailPulse columns.
                  </p>

                  <button
                    className="primary"
                    type="submit"
                    disabled={busy || !file}
                  >
                    {busy ? 'Please wait…' : 'Upload dataset'}
                    <FileUp size={16} />
                  </button>
                </form>
              </div>

              <div className="panel" style={{ marginTop: 20 }}>
                <div className="paneltop">
                  <div>
                    <div className="eyebrow">REVIEW QUEUE</div>
                    <h2>Pending datasets</h2>
                    <p>
                      {datasets.length} dataset(s) waiting for review.
                    </p>
                  </div>

                  <button
                    type="button"
                    className="iconbtn"
                    onClick={() => loadPending()}
                    disabled={busy}
                    aria-label="Refresh queue"
                  >
                    <RefreshCw size={18} />
                  </button>
                </div>

                {datasets.length === 0 ? (
                  <p className="subtitle">
                    No pending datasets right now.
                  </p>
                ) : (
                  <div className="tablewrap">
                    <table>
                      <thead>
                        <tr>
                          <th>File</th>
                          <th>Rows</th>
                          <th>Date range</th>
                          <th>Uploaded</th>
                          <th>Review</th>
                        </tr>
                      </thead>

                      <tbody>
                        {datasets.map(d => (
                          <tr key={d.id}>
                            <td>
                              <b>{d.filename}</b>
                              <small>{d.id}</small>
                            </td>

                            <td>
                              {Number(d.row_count).toLocaleString('en-IN')}
                            </td>

                            <td>
                              {d.date_from || '—'} to {d.date_to || '—'}
                            </td>

                            <td>
                              {d.created_at
                                ? new Date(d.created_at).toLocaleString('en-IN')
                                : '—'}
                            </td>

                            <td>
                              <div className="datechoose">
                                <button
                                  type="button"
                                  className="primary"
                                  disabled={busy}
                                  onClick={() =>
                                    reviewDataset(d.id, 'approve')
                                  }
                                >
                                  <CheckCircle2 size={15} />
                                  Approve
                                </button>

                                <button
                                  type="button"
                                  className="iconbtn"
                                  disabled={busy}
                                  onClick={() =>
                                    reviewDataset(d.id, 'reject')
                                  }
                                  aria-label="Reject dataset"
                                >
                                  <XCircle size={17} />
                                </button>
                              </div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </>
          )}

          {message && (
            <div className="status" style={{ marginTop: 16 }}>
              {message}
            </div>
          )}

          {error && (
            <div className="errorbox" style={{ marginTop: 16 }}>
              {error}
            </div>
          )}

          <footer>
            RailPulse <span>·</span> Private dataset administration
          </footer>
        </div>
      </section>
    </main>
  );
}
