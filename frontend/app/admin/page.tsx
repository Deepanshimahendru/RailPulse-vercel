
'use client';

import { useEffect, useState } from 'react';
import {
  ArrowLeft,
  FileUp,
  LogOut,
  ShieldCheck,
  TrainFront,
  Activity
} from 'lucide-react';
type ArrivalReport = {
  timetable_id: string;
  train_number: string;
  journey_date: string;
  station_code: string;
  scheduled_arrival: string;
  actual_arrival: string;
  delay_minutes: number;
  reported_by: string;
  created_at: string;
};
const API = (
  process.env.NEXT_PUBLIC_ADMIN_API_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  'http://localhost:8002'
).replace(/\/$/, '');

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
  const [arrivalReports, setArrivalReports] = useState<ArrivalReport[]>([]);
  const [reportsLoading, setReportsLoading] = useState(false);
  const [trainFilter, setTrainFilter] = useState('All');
  const [dateFilter, setDateFilter] = useState('All');
  const [stationFilter, setStationFilter] = useState('All');

  const filteredReports = arrivalReports.filter(report =>
  (trainFilter === 'All' || report.train_number === trainFilter) &&
  (dateFilter === 'All' || report.journey_date === dateFilter) &&
  (stationFilter === 'All' || report.station_code === stationFilter)
  );
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [auth, setAuth] = useState('');

  const [timetableFile, setTimetableFile] = useState<File | null>(null);
  const [operationalFile, setOperationalFile] = useState<File | null>(null);

  const [timetableId, setTimetableId] = useState('');

  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
async function loadArrivalReports(token: string) {
  setReportsLoading(true);

  try {
    const response = await fetch(`${API}/api/admin/arrivals`, {
      headers: { Authorization: `Basic ${token}` },
      cache: 'no-store'
    });

    const data = await readResponse(response);
    setArrivalReports(data.reports || []);
  } catch (err) {
    setError(
      err instanceof Error ? err.message : 'Could not load arrival reports.'
    );
  } finally {
    setReportsLoading(false);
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

      await readResponse(response);

      setAuth(token);
      await loadArrivalReports(token);
      setMessage('Admin login successful.');
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Login failed.'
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

      setTimetableId(data.timetable_id);
      setMessage(
        `${data.message} ${data.trains} trains and ${data.rows} stops uploaded. Timetable ID: ${data.timetable_id}`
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

  async function uploadOperational(e: React.FormEvent) {
    e.preventDefault();

    if (!operationalFile || !auth || !timetableId.trim()) return;

    setBusy(true);
    setError('');
    setMessage('');

    try {
      const body = new FormData();
      body.append('file', operationalFile);

      const response = await fetch(
        `${API}/api/admin/timetables/${encodeURIComponent(
          timetableId.trim()
        )}/arrivals/upload`,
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
        `${data.message} Saved: ${data.saved}. Failed: ${data.failed}.`
      );

      if (data.failed > 0) {
        setError(
          (data.errors || [])
            .map((item: { row: number; error: string }) =>
              `Row ${item.row}: ${item.error}`
            )
            .join(' | ')
        );
      }

      setOperationalFile(null);

      const picker = document.getElementById(
        'operational-file'
      ) as HTMLInputElement | null;

      if (picker) picker.value = '';
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Operational upload failed.'
      );
    } finally {
      setBusy(false);
    }
  }

  function logout() {
    setAuth('');
    setUsername('');
    setPassword('');
    setTimetableFile(null);
    setOperationalFile(null);
    setTimetableId('');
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
            Operational data management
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

        <div
  className="content"
  style={{
    width: '100%',
    maxWidth: 1050,
    margin: '0 auto',
    boxSizing: 'border-box'
  }}
>
          <div className="eyebrow">RAILWAY DATA MANAGEMENT</div>
          <h1>Admin portal</h1>

          <p className="subtitle">
            Manage train timetables and incoming operational arrival reports.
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

              <button
                className="primary"
                type="submit"
                disabled={busy}
                style={{ marginTop: 4, minWidth: 130 }}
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
                    <div className="eyebrow">INCOMING RAILWAY DATA</div>
                    <h2>Upload operational arrivals</h2>
                  </div>

                  <div className="roundicon">
                    <Activity />
                  </div>
                </div>

                <form onSubmit={uploadOperational}>
                  <label
                    htmlFor="timetable-id"
                    style={{ display: 'block', fontWeight: 350 }}
                  >
                    Approved timetable ID
                  </label>

                  <input
                    id="timetable-id"
                    type="text"
                    value={timetableId}
                    onChange={e => setTimetableId(e.target.value)}
                    placeholder="Timetable ID returned after upload"
                    required
                    style={fieldStyle}
                  />

                  <label
                    htmlFor="operational-file"
                    style={{ display: 'block', fontWeight: 600 }}
                  >

                  </label>

                  <input
                    id="operational-file"
                    type="file"
                    accept=".csv"
                    onChange={e =>
                      setOperationalFile(e.target.files?.[0] || null)
                    }
                    required
                  />
                    <p>
                    CSV only. Maximum file size: 50 MB.
                  </p>
                  <button
                    className="primary"
                    type="submit"
                    disabled={
                      busy || !operationalFile || !timetableId.trim()
                    }
                  >
                    {busy ? 'Please wait…' : 'Upload operational data'}
                    <FileUp size={16} />
                  </button>
                </form>
              </div>
            </>
          )}
<section
  style={{
    marginTop: 28,
    padding: 22,
    background: '#fff',
    border: '1px solid #e2e8f0',
    borderRadius: 14
  }}
>{auth && (
  <div style={{
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 12,
    marginBottom: 18
  }}>
    <div>
      <h2 style={{ margin: 0, fontSize: 20 }}>
        Uploaded Station Arrival Reports
      </h2>
      <p style={{ margin: '6px 0 0', color: '#64748b', fontSize: 13 }}>
        {arrivalReports.length} reports available
      </p>
    </div>

    <button
      type="button"
      onClick={() => loadArrivalReports(auth)}
      disabled={reportsLoading}
      style={{
        padding: '10px 16px',
        border: 'none',
        borderRadius: 8,
        background: '#1d4ed8',
        color: '#fff',
        cursor: 'pointer',
        fontWeight: 600
      }}
    >
      {reportsLoading ? 'Loading...' : '↻ Refresh Reports'}
    </button>
  </div>
)}
  {reportsLoading ? (
    <p>Loading arrival reports...</p>
  ) : arrivalReports.length === 0 ? (
    <p style={{ color: '#64748b' }}>No arrival reports found.</p>
  ) : (
    <div style={{ overflowX: 'auto' }}>
      <table style={{
        width: '100%',
        borderCollapse: 'collapse',
        fontSize: 13,
        minWidth: 850
      }}>
        <thead>
  <tr style={{ background: '#f1f5f9', textAlign: 'left' }}>
    <th style={{ padding: 12, borderBottom: '1px solid #e2e8f0' }}>
      Train
      <select
        value={trainFilter}
        onChange={(e) => setTrainFilter(e.target.value)}
        style={{ display: 'block', marginTop: 5, maxWidth: 110 }}
      >
        <option value="All">All trains</option>
        {arrivalReports.map(r => r.train_number).filter((value, index, array) => array.indexOf(value) === index).map(train => (
          <option key={train} value={train}>{train}</option>
        ))}
      </select>
    </th>

    <th style={{ padding: 12, borderBottom: '1px solid #e2e8f0' }}>
      Journey Date
      <select
        value={dateFilter}
        onChange={(e) => setDateFilter(e.target.value)}
        style={{ display: 'block', marginTop: 5, maxWidth: 130 }}
      >
        <option value="All">All dates</option>
{arrivalReports.map(r => r.journey_date).filter((value, index, array) => array.indexOf(value) === index).sort().reverse().map(date => (          <option key={date} value={date}>{date}</option>
        ))}
      </select>
    </th>

    <th style={{ padding: 12, borderBottom: '1px solid #e2e8f0' }}>
      Station
      <select
        value={stationFilter}
        onChange={(e) => setStationFilter(e.target.value)}
        style={{ display: 'block', marginTop: 5, maxWidth: 110 }}
      >
        <option value="All">All stations</option>
{arrivalReports.map(r => r.station_code).filter((value, index, array) => array.indexOf(value) === index).map(station => (          <option key={station} value={station}>{station}</option>
        ))}
      </select>
    </th>

    {['Scheduled Arrival', 'Actual Arrival', 'Delay (min)', 'Reported By'].map(heading => (
      <th key={heading} style={{
        padding: 12,
        borderBottom: '1px solid #e2e8f0',
        whiteSpace: 'nowrap'
      }}>
        {heading}
      </th>
    ))}
  </tr>
</thead>

        <tbody>
          {filteredReports.map((report, index) => (
            <tr key={`${report.timetable_id}-${report.journey_date}-${report.station_code}-${index}`}>
              <td style={{ padding: 12, borderBottom: '1px solid #e2e8f0' }}>
                {report.train_number}
              </td>
              <td style={{ padding: 12, borderBottom: '1px solid #e2e8f0' }}>
                {report.journey_date}
              </td>
              <td style={{ padding: 12, borderBottom: '1px solid #e2e8f0' }}>
                {report.station_code}
              </td>
              <td style={{ padding: 12, borderBottom: '1px solid #e2e8f0', whiteSpace: 'nowrap' }}>
                {new Date(report.scheduled_arrival).toLocaleString('en-IN')}
              </td>
              <td style={{ padding: 12, borderBottom: '1px solid #e2e8f0', whiteSpace: 'nowrap' }}>
                {new Date(report.actual_arrival).toLocaleString('en-IN')}
              </td>
              <td style={{
                padding: 12,
                borderBottom: '1px solid #e2e8f0',
                fontWeight: 600,
                color: report.delay_minutes > 0 ? '#dc2626' : '#16a34a'
              }}>
                {report.delay_minutes}
              </td>
              <td style={{ padding: 12, borderBottom: '1px solid #e2e8f0' }}>
                {report.reported_by}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )}
</section>
         {message && (
  <div
    className="status"
    style={{
      marginTop: 16,
      padding: '12px 16px',
      background: '#dcfce7',
      color: '#166534',
      border: '1px solid #86efac',
      borderRadius: 8,
      fontWeight: 600,
      fontSize: 14
    }}
  >
    ✓ {message}
  </div>
)}

          {error && (
            <div className="errorbox" style={{ marginTop: 16 }}>
              {error}
            </div>
          )}

          <footer>
            RailPulse <span>·</span> Private data administration
          </footer>
        </div>
      </section>
    </main>
  );
}
