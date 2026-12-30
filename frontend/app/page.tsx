
'use client';

import { useEffect, useMemo, useState } from 'react';
import {
  ArrowRight, CalendarDays, ChevronLeft, ChevronRight, Moon,
  Search, ShieldCheck, Sun, TrainFront, X
} from 'lucide-react';
import {
  CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis
} from 'recharts';

const API = (process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8002').replace(/\/$/, '');

type Train = {
  train_number: string;
  train_name: string;
  category: string;
  label: string;
};

type Journey = {
  train_number: string;
  train_name: string;
  journey_date: string;
  summary: any;
  route: any[];
};

type Prediction = {
  status: string;
  reason?: string;
  as_of?: any;
  upcoming?: any[];
  notes?: string[];
};

const time = (v: any) => {
  if (!v) return '—';
  const d = new Date(v);
  return Number.isNaN(d.getTime())
    ? String(v)
    : d.toLocaleTimeString('en-IN', {
        hour: '2-digit',
        minute: '2-digit',
        hour12: false
      });
};

const parseDate = (value: string) => {
  const [y, m, d] = value.split('-').map(Number);
  return new Date(y, m - 1, d);
};

const dateKey = (d: Date) => {
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
};

export default function Home() {
  const [dark, setDark] = useState(false);

  const [query, setQuery] = useState('');
  const [trains, setTrains] = useState<Train[]>([]);
  const [train, setTrain] = useState<Train | null>(null);

  const [dates, setDates] = useState<string[]>([]);
  const [historicalDates, setHistoricalDates] = useState<string[]>([]);
  const [operationalDates, setOperationalDates] = useState<string[]>([]);
  const [timetableByDate, setTimetableByDate] = useState<Record<string, string>>({});
  const [holidayDates, setHolidayDates] = useState<Record<string, string>>({});
  const [journeyDate, setJourneyDate] = useState('');
  const [visibleMonth, setVisibleMonth] = useState(new Date());

  const [journey, setJourney] = useState<Journey | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [asOf, setAsOf] = useState('');

  // Operational timetable is selected automatically from the chosen date.
  const [operationalPrediction, setOperationalPrediction] = useState<any>(null);
  const [operationalBusy, setOperationalBusy] = useState(false);
  const [operationalError, setOperationalError] = useState('');

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!query.trim()) {
      setTrains([]);
      return;
    }

    const controller = new AbortController();

    const t = setTimeout(() => {
      fetch(`${API}/api/trains?q=${encodeURIComponent(query)}&limit=12`, {
        signal: controller.signal
      })
        .then(r => {
          if (!r.ok) throw new Error('Train search failed');
          return r.json();
        })
        .then(setTrains)
        .catch(e => {
          if (e.name !== 'AbortError') setTrains([]);
        });
    }, 250);

    return () => {
      clearTimeout(t);
      controller.abort();
    };
  }, [query]);

  const availableDates = useMemo(() => new Set(dates), [dates]);

  const calendarDays = useMemo(() => {
    const year = visibleMonth.getFullYear();
    const month = visibleMonth.getMonth();

    const first = new Date(year, month, 1);
    const offset = (first.getDay() + 6) % 7;

    const start = new Date(year, month, 1 - offset);

    return Array.from({ length: 42 }, (_, i) => {
      const d = new Date(start);
      d.setDate(start.getDate() + i);
      return d;
    });
  }, [visibleMonth]);

  const minYear = dates.length
    ? parseDate(dates[0]).getFullYear()
    : visibleMonth.getFullYear();

  const maxYear = dates.length
    ? parseDate(dates[dates.length - 1]).getFullYear()
    : visibleMonth.getFullYear();

  async function chooseTrain(t: Train) {
    setTrain(t);
    setJourney(null);
    setPrediction(null);
    setAsOf('');
    setQuery(t.label);
    setTrains([]);
    setDates([]);
    setHistoricalDates([]);
    setOperationalDates([]);
    setTimetableByDate({});
    setJourneyDate('');
    setOperationalPrediction(null);
    setOperationalError('');
    setError('');

    try {
      const r = await fetch(`${API}/api/trains/${encodeURIComponent(t.train_number)}/availability`);
      const availability = await r.json();
      if (!r.ok) throw new Error(availability.detail || 'Could not load available dates');

      const sortedDates = availability.dates || [];
      setDates(sortedDates);
      setHistoricalDates(availability.historical_dates || []);
      setOperationalDates(availability.operational_dates || []);
      setTimetableByDate(availability.timetable_by_date || {});
      setHolidayDates(availability.holiday_dates || {});

      if (sortedDates.length) {
        const latest = sortedDates[sortedDates.length - 1];
        setJourneyDate(latest);
        setVisibleMonth(parseDate(latest));
      }
    } catch (e: any) {
      setError(e.message || 'Could not load journey dates.');
    }
  }

  function selectDate(d: string) {
    setJourneyDate(d);
    setJourney(null);
    setPrediction(null);
    setOperationalPrediction(null);
    setOperationalError('');
    setAsOf('');
    setError('');
  }

  async function loadJourney() {
    if (!train || !journeyDate) return;
    setBusy(true);
    setError('');
    setJourney(null);
    setPrediction(null);
    setOperationalPrediction(null);
    setOperationalError('');

    const hasHistorical = historicalDates.includes(journeyDate);
    const timetableIdForDate = timetableByDate[journeyDate];

    try {
      if (hasHistorical) {
        const journeyResponse = await fetch(
          `${API}/api/trains/${encodeURIComponent(train.train_number)}/journey?journey_date=${journeyDate}`
        );
        const journeyData = await journeyResponse.json();
        if (!journeyResponse.ok) throw new Error(journeyData.detail || 'Historical journey unavailable');
        setJourney(journeyData);

        const predictionResponse = await fetch(
          `${API}/api/trains/${encodeURIComponent(train.train_number)}/prediction?journey_date=${journeyDate}`
        );
        const predictionData = await predictionResponse.json();
        if (predictionResponse.ok) setPrediction(predictionData);
      }

      if (timetableIdForDate) {
        const params = new URLSearchParams({ journey_date: journeyDate, timetable_id: timetableIdForDate });
        const operationalResponse = await fetch(
          `${API}/api/operational/trains/${encodeURIComponent(train.train_number)}/prediction?${params.toString()}`
        );
        const operationalData = await operationalResponse.json();
        if (!operationalResponse.ok) {
          setOperationalError(operationalData.detail || 'Operational prediction unavailable for this date.');
        } else if (operationalData.status === 'ok') {
          setOperationalPrediction(operationalData);
        } else {
          setOperationalError(operationalData.reason || 'Operational prediction unavailable for this date.');
        }
      }

      if (!hasHistorical && !timetableIdForDate) {
        setError('No historical journey or station-reported operational data is available for this date.');
      }
    } catch (e: any) {
      setError(e.message || 'Could not load predictions. Check that the API is reachable.');
    } finally {
      setBusy(false);
    }
  }

  async function predict() {
    if (!train || !journeyDate) return;

    setBusy(true);
    setError('');

    try {
      const suffix = asOf ? `&as_of_pos=${asOf}` : '';

      const r = await fetch(
        `${API}/api/trains/${train.train_number}/prediction?journey_date=${journeyDate}${suffix}`
      );

      const data = await r.json();

      if (!r.ok) throw new Error(data.detail || 'Prediction unavailable');

      setPrediction(data);
    } catch (e: any) {
      setError(e.message || 'Prediction unavailable');
    } finally {
      setBusy(false);
    }
  }


  const summary = journey?.summary;
  const route = journey?.route || [];

  const monthName = visibleMonth.toLocaleDateString('en-IN', {
    month: 'long',
    year: 'numeric'
  });

  return (
    <main className={dark ? 'shell dark' : 'shell'}>

      <aside className="sidebar">
        <div className="brand">
          <div className="brandmark"><TrainFront size={23} /></div>
          <div>
            <b>RailPulse</b>
            <small>RAILWAY INTELLIGENCE</small>
          </div>
        </div>

        <div className="navlabel">WORKSPACE</div>

        <div className="navitem active">
          <Search size={18} /> Check Your Train
        </div>

        <a className="navitem" href="/admin">
          <ShieldCheck size={18} /> Admin
        </a>

        <div className="sidebottom">
          <div className="status">
            <span className="pulse" /> Historical data mode
          </div>
          <div className="sidefoot">
            A railway analytics prototype<br />Built with RailPulse
          </div>
        </div>
      </aside>

      <section className="main">

        <header className="topbar">
          <div className="crumb">
            RailPulse <span>/</span> Check Your Train
          </div>

          <div className="topright">
            <span className="datechip">
              <CalendarDays size={15} /> Historical + station reports
            </span>

            <button
              className="iconbtn"
              onClick={() => setDark(!dark)}
              aria-label="Toggle theme"
            >
              {dark ? <Sun size={18} /> : <Moon size={18} />}
            </button>

            <div className="avatar">RP</div>
          </div>
        </header>

        <div className="content">

          <div className="eyebrow">RAILWAY OPERATIONS · INSIGHTS</div>

          <h1>Good day. Check your train.</h1>

          <p className="subtitle">
            One search, one calendar, and all available historical and station-reported predictions.
          </p>

          <div className="panel trainpanel">

            <div className="paneltop">
              <div>
                <div className="eyebrow">TRAIN EXPLORER</div>
                <h2>Find a train journey</h2>
                <p>Search by train number or train name.</p>
              </div>

              <div className="roundicon"><Search /></div>
            </div>

            <div className="searchbox">
              <Search size={18} />

              <input
                value={query}
                onChange={e => setQuery(e.target.value)}
                placeholder="Try 12951 or Rajdhani Express"
              />

              {query && (
                <button
                  onClick={() => {
                    setQuery('');
                    setTrain(null);
                    setDates([]);
                    setHistoricalDates([]);
                    setOperationalDates([]);
                    setTimetableByDate({});
                    setJourneyDate('');
                    setJourney(null);
                    setPrediction(null);
                    setError('');
                  }}
                >
                  Clear
                </button>
              )}
            </div>

            {trains.length > 0 && (
              <div className="suggestions">
                {trains.map(t => (
                  <button
                    key={t.train_number}
                    onClick={() => chooseTrain(t)}
                  >
                    <span className="trainmini">
                      <TrainFront size={17} />
                    </span>

                    <span>
                      <b>{t.train_number} · {t.train_name}</b>
                      <small>{t.category || 'Train'} service</small>
                    </span>

                    <ArrowRight size={16} />
                  </button>
                ))}
              </div>
            )}

            {train && (
              <div className="calendarsection">

                <div className="selectedtrain">
                  <div>
                    <label>SELECTED TRAIN</label>
                    <b>{train.train_number} · {train.train_name}</b>
                  </div>

                  <button
                    className="iconbtn"
                    onClick={() => {
                      setTrain(null);
                      setDates([]);
                      setHistoricalDates([]);
                      setOperationalDates([]);
                      setTimetableByDate({});
                      setJourneyDate('');
                      setJourney(null);
                      setPrediction(null);
                      setQuery('');
                    }}
                    aria-label="Remove selected train"
                  >
                    <X size={17} />
                  </button>
                </div>

                <div className="calendarcard">

                  <div className="calendarheading">
                    <div>
                      <div className="eyebrow">JOURNEY DATE</div>
                      <h3>Select a date</h3>
                    </div>

                    <div className="calendarnavigation">

                      <button
                        className="iconbtn"
                        aria-label="Previous month"
                        onClick={() => setVisibleMonth(
                          new Date(
                            visibleMonth.getFullYear(),
                            visibleMonth.getMonth() - 1,
                            1
                          )
                        )}
                      >
                        <ChevronLeft size={19} />
                      </button>

                      <select
                        aria-label="Select month"
                        value={visibleMonth.getMonth()}
                        onChange={e => setVisibleMonth(
                          new Date(
                            visibleMonth.getFullYear(),
                            Number(e.target.value),
                            1
                          )
                        )}
                      >
                        {Array.from({ length: 12 }, (_, i) => (
                          <option key={i} value={i}>
                            {new Date(2025, i, 1).toLocaleDateString(
                              'en-IN',
                              { month: 'long' }
                            )}
                          </option>
                        ))}
                      </select>

                      <select
                        aria-label="Select year"
                        value={visibleMonth.getFullYear()}
                        onChange={e => setVisibleMonth(
                          new Date(
                            Number(e.target.value),
                            visibleMonth.getMonth(),
                            1
                          )
                        )}
                      >
                        {Array.from(
                          { length: maxYear - minYear + 1 },
                          (_, i) => minYear + i
                        ).map(y => (
                          <option key={y} value={y}>{y}</option>
                        ))}
                      </select>

                      <button
                        className="iconbtn"
                        aria-label="Next month"
                        onClick={() => setVisibleMonth(
                          new Date(
                            visibleMonth.getFullYear(),
                            visibleMonth.getMonth() + 1,
                            1
                          )
                        )}
                      >
                        <ChevronRight size={19} />
                      </button>

                    </div>
                  </div>

                  <div className="calendarlegend">
                    <span><i className="availabledot" /> Historical</span>
                    <span><i className="selecteddot" /> Admin report</span>
                    <span><i className="unavailabledot" /> No data</span>
                  </div>

                  <div className="calendarweek">
                    {['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'].map(d => (
                      <span key={d}>{d}</span>
                    ))}
                  </div>

                  <div className="calendardays">
                    {calendarDays.map((d, i) => {
                      const key = dateKey(d);
                      const inMonth =
                        d.getMonth() === visibleMonth.getMonth();

                      const available = availableDates.has(key);
                      const selected = journeyDate === key;
                      const holidayName = holidayDates[key];

                      return (
                        <button
                          key={`${key}-${i}`}
                          disabled={!inMonth || !available}
                          onClick={() => selectDate(key)}
                          className={[
                            'calendarday',
                            !inMonth ? 'outside' : '',
                            !available ? 'unavailable' : (operationalDates.includes(key) ? 'selected' : 'available'),
                            selected ? 'active-date' : ''
                          ].filter(Boolean).join(' ')}
                          title={
                            available
                              ? `Journey available on ${key}`
                              : 'No journey available on this date'
                          }
                       >
  <span>{d.getDate()}</span>
  {holidayName && (
    <span className="holiday-mark" title={holidayName}>H</span>
  )}
</button>
                      );
                    })}
                  </div>

                  <div className="calendarfooter">
                    <div>
                      <small>SELECTED JOURNEY DATE</small>
                      <b>
                        {journeyDate
                          ? parseDate(journeyDate).toLocaleDateString(
                              'en-IN',
                              {
                                day: '2-digit',
                                month: 'long',
                                year: 'numeric'
                              }
                            )
                          : 'Select an available date'}
                      </b>
                    </div>

                    <button
                      className="primary"
                      onClick={loadJourney}
                      disabled={busy || !journeyDate}
                    >
                      {busy ? 'Loading predictions…' : 'Analyse & predict'}
                      <ArrowRight size={16} />
                    </button>
                  </div>

                </div>
              </div>
            )}
          </div>

          {(operationalPrediction || operationalError) && (
            <div className="panel predictpanel">
              <div className="eyebrow">STATION-REPORTED RUNNING STATUS</div>
              <h2>Operational delay prediction</h2>
              {operationalError && <div className="notice">{operationalError}</div>}
              {operationalPrediction && (
                <div className="predictionresult">
                  <div className="resulthead">
                    <b>Latest station report</b>
                    <span>{operationalPrediction.latest_reported_station || '—'} · {operationalPrediction.latest_reported_delay_min ?? '—'} min delay</span>
                  </div>
                  <p>Prediction starts from <b>{operationalPrediction.as_of?.station_name || operationalPrediction.as_of?.station_code}</b> ({operationalPrediction.as_of?.delay_min ?? '—'} min reported delay).</p>
                  <div className="tablewrap">
                    <table>
                      <thead><tr><th>Upcoming station</th><th>Scheduled</th><th>Predicted arrival</th><th>Predicted delay</th></tr></thead>
                      <tbody>{(operationalPrediction.upcoming || []).map((p: any, i: number) => (
                        <tr key={`${p.station_code}-${i}`}>
                          <td><b>{p.station_name}</b><small>{p.station_code}</small></td>
                          <td>{time(p.scheduled_arrival)}</td><td>{time(p.predicted_arrival)}</td>
                          <td>{p.predicted_delay_min == null ? '—' : `${Number(p.predicted_delay_min).toFixed(1)} min`}</td>
                        </tr>
                      ))}</tbody>
                    </table>
                  </div>
                  <h3 className="sectiontitle">Journey delay progression</h3>
<p className="fineprint">
  Latest station delay and predicted delays at upcoming stations,
  compared with the on-time schedule.
</p>

<div style={{ width: '100%', height: 280 }}>
  <ResponsiveContainer width="100%" height="100%">
    <LineChart
      data={[
        {
          station_name:
            operationalPrediction.as_of?.station_name ||
            operationalPrediction.latest_reported_station,
          delay_min: Number(
            operationalPrediction.as_of?.delay_min ??
            operationalPrediction.latest_reported_delay_min
          ),
          scheduled_delay_min: 0
        },
        ...(operationalPrediction.upcoming || []).map((p: any) => ({
          station_name: p.station_name,
          delay_min:
            p.predicted_delay_min == null
              ? null
              : Number(p.predicted_delay_min),
          scheduled_delay_min: 0
        }))
      ]}
      margin={{ top: 15, right: 20, left: 5, bottom: 45 }}
    >
      <CartesianGrid
        strokeDasharray="3 3"
        vertical={false}
        stroke="var(--grid)"
      />
      <XAxis
        dataKey="station_name"
        angle={-25}
        textAnchor="end"
        interval={0}
        height={65}
        tick={{ fill: 'var(--muted)', fontSize: 11 }}
      />
      <YAxis
        label={{
          value: 'Delay (minutes)',
          angle: -90,
          position: 'insideLeft'
        }}
      />
      <Tooltip />
      <Line
        type="monotone"
        dataKey="delay_min"
        name="Reported / predicted delay"
        stroke="#27866f"
        strokeWidth={3}
        dot={{ r: 5 }}
      />
      <Line
        type="monotone"
        dataKey="scheduled_delay_min"
        name="Scheduled (on time)"
        stroke="#888888"
        strokeDasharray="5 5"
        dot={false}
      />
    </LineChart>
  </ResponsiveContainer>
</div>
                  {operationalPrediction.weather_note && <p className="fineprint">{operationalPrediction.weather_note}</p>}
                </div>
              )}
            </div>
          )}

          {journey && (
            <>
              <div className="journeytitle">
                <div>
                  <div className="eyebrow">{journey.journey_date}</div>
                  <h2>{journey.train_name}</h2>
                  <p>
                    {summary?.origin?.[0] || 'Origin'}
                    <ArrowRight size={14} />
                    {summary?.destination?.[0] || 'Destination'}
                  </p>
                </div>

                <div className="metrics">
                  <div>
                    <b>{summary?.stations ?? '—'}</b>
                    <small>Stops</small>
                  </div>
                  <div>
                    <b>{summary?.recorded_stations ?? '—'}</b>
                    <small>Recorded</small>
                  </div>
                  <div>
                    <b>
                      {summary?.max_delay_min == null
                        ? '—'
                        : `${Math.round(summary.max_delay_min)} min`}
                    </b>
                    <small>Peak delay</small>
                  </div>
                </div>
              </div>

              <div className="panel">
                <div className="panelheading">
                  <div>
                    <div className="eyebrow">ROUTE TIMELINE</div>
                    <h2>Station-by-station journey</h2>
                  </div>

                  <span className="legend">
                    <i /> Scheduled
                    <i className="actualdot" /> Recorded
                  </span>
                </div>

                <div className="route">
                  {route.map((r: any, i: number) => (
                    <div
                      className="stop"
                      key={`${r.seq}-${r.station_code}`}
                    >
                      <div className="rail">
                        <span className={r.recorded ? 'dot recorded' : 'dot'} />
                        {i < route.length - 1 && <span className="line" />}
                      </div>

                      <div className="stopbody">
                        <div className="stopname">
                          <b>{r.station_name || r.station_code}</b>
                          <small>{r.station_code} · {r.role}</small>
                        </div>

                        <div className="stopdata">
                          <span>
                            <small>Scheduled</small>
                            {time(r.scheduled_arrival)}
                          </span>

                          <span>
                            <small>Actual</small>
                            {time(r.actual_arrival)}
                          </span>

                          <span className={r.observed_delay > 0 ? 'late' : ''}>
                            <small>Delay</small>
                            {r.observed_delay == null
                              ? '—'
                              : `${Math.round(r.observed_delay)} min`}
                          </span>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="panel predictpanel">
                <div>
                  <div className="eyebrow">MODEL ESTIMATES</div>
                  <h2>Explore upcoming delay</h2>
                  <p>
                    Choose a station with a recorded delay to begin the prediction.
                  </p>
                </div>

                <div className="datechoose">
                  <select
                    value={asOf}
                    onChange={e => setAsOf(e.target.value)}
                  >
                    <option value="">Use latest eligible recorded station</option>

                    {route
                      .filter((r: any) => r.recorded && r.role !== 'Destination')
                      .map((r: any) => (
                        <option
                          key={r.seq}
                          value={r.route_pos ?? r.seq}
                        >
                          {r.station_name || r.station_code}
                        </option>
                      ))}
                  </select>

                  <button
                    className="primary"
                    onClick={predict}
                    disabled={busy}
                  >
                    {busy ? 'Working…' : 'Refresh historical prediction'}
                    <ArrowRight size={16} />
                  </button>
                </div>

                {prediction && (
                  <div className="predictionresult">
                    {prediction.status !== 'ok' ? (
                      <p className="notice">{prediction.reason}</p>
                    ) : (
                      <>
                        <div className="resulthead">
                          <b>Upcoming station estimates</b>
                          <span>
                            Starting from {prediction.as_of?.station_name || 'recorded station'}
                          </span>
                        </div>

                        {prediction.upcoming && prediction.upcoming.length > 0 && (
                          <div className="panel chartpanel" style={{ marginTop: 20 }}>
                            <div className="eyebrow">PREDICTIVE TREND</div>
                            <h2>Expected delay across upcoming stations</h2>

                            <ResponsiveContainer width="100%" height={280}>
                              <LineChart
                                data={prediction.upcoming}
                                margin={{
                                  top: 15,
                                  right: 20,
                                  left: 5,
                                  bottom: 45
                                }}
                              >
                                <CartesianGrid
                                  strokeDasharray="3 3"
                                  vertical={false}
                                  stroke="var(--grid)"
                                />

                                <XAxis
                                  dataKey="station_name"
                                  angle={-25}
                                  textAnchor="end"
                                  interval={0}
                                  height={65}
                                  tick={{
                                    fill: 'var(--muted)',
                                    fontSize: 11
                                  }}
                                />

                                <YAxis
                                  tick={{
                                    fill: 'var(--muted)',
                                    fontSize: 11
                                  }}
                                  label={{
                                    value: 'Delay (minutes)',
                                    angle: -90,
                                    position: 'insideLeft'
                                  }}
                                />

                                <Tooltip />

                                <Line
                                  type="monotone"
                                  dataKey="predicted_delay_min"
                                  name="Predicted delay"
                                  stroke="#27866f"
                                  strokeWidth={3}
                                  dot={{ r: 4 }}
                                  activeDot={{ r: 6 }}
                                />
                              </LineChart>
                            </ResponsiveContainer>

                            <small>
                              Model-estimated arrival delay at each upcoming station.
                            </small>
                          </div>
                        )}

                        <div className="tablewrap">
                          <table>
                            <thead>
                              <tr>
                                <th>Station</th>
                                <th>Scheduled</th>
                                <th>Estimated arrival</th>
                                <th>Estimated delay</th>
                                <th>Alert</th>
                                <th>Weather</th>
                              </tr>
                            </thead>

                            <tbody>
                              {prediction.upcoming?.map((p: any, i: number) => (
                                <tr key={i}>
                                  <td>
                                    <b>{p.station_name}</b>
                                    <small>{p.station_code}</small>
                                  </td>

                                  <td>{time(p.scheduled_arrival)}</td>
                                  <td>{time(p.predicted_arrival)}</td>

                                  <td>
                                    {p.predicted_delay_min == null
                                      ? '—'
                                      : `${Math.round(p.predicted_delay_min)} min`}
                                  </td>

                                  <td>
                                    {p.predicted_delay_min == null
                                      ? '—'
                                      : p.predicted_delay_min >= 60
                                        ? <span className="alertpill">⚑ High delay</span>
                                        : p.predicted_delay_min >= 15
                                          ? '⚑ Monitor'
                                          : '✓ Low delay'}
                                  </td>
                                  <td>
  {p.precipitation != null && p.precipitation > 0
    ? <span className="alertpill">🌧 Rain</span>
    : '—'}
  {p.temperature != null && (
    <small>{p.temperature}°C</small>
  )}
</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>

                        <p className="fineprint">
                          The first estimate uses recorded running information.
                          Later estimates are chained predictions and may become less reliable.
                        </p>
                      </>
                    )}
                  </div>
                )}
              </div>
            </>
          )}

          {error && <div className="errorbox">{error}</div>}

          <footer>
            RailPulse <span>·</span> Historical railway analytics and delay estimation
          </footer>

        </div>
      </section>
    </main>
  );
}
