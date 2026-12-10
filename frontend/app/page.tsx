'use client';
import { useEffect, useMemo, useState } from 'react';
import { Activity, ArrowRight, BarChart3, Bell, CalendarDays, ChevronDown, Clock3, Compass, Gauge, MapPin, Menu, Moon, Search, ShieldCheck, Sun, TrainFront, TrendingUp } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

const API = (process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000').replace(/\/$/, '');
type Train = {train_number:string;train_name:string;category:string;label:string};
type Journey = {train_number:string;train_name:string;journey_date:string;summary:any;route:any[]};
type Prediction = {status:string;reason?:string;as_of?:any;upcoming?:any[];notes?:string[]};
const fmt = (v:any) => v == null || v === '' ? '—' : String(v);
const time = (v:any) => { if(!v) return '—'; const d=new Date(v); return Number.isNaN(d.getTime())?String(v):d.toLocaleTimeString('en-IN',{hour:'2-digit',minute:'2-digit',hour12:false}); };

export default function Home(){
 const [tab,setTab]=useState('Overview'),[dark,setDark]=useState(false),[query,setQuery]=useState(''),[trains,setTrains]=useState<Train[]>([]),[train,setTrain]=useState<Train|null>(null),[dates,setDates]=useState<string[]>([]),[journeyDate,setJourneyDate]=useState(''),[journey,setJourney]=useState<Journey|null>(null),[prediction,setPrediction]=useState<Prediction|null>(null),[asOf,setAsOf]=useState(''),[overview,setOverview]=useState<any>(null),[reports,setReports]=useState<any>(null),[busy,setBusy]=useState(false),[error,setError]=useState('') ,[modelInfo,setModelInfo]=useState<any>(null);
 useEffect(()=>{fetch(`${API}/api/overview`).then(r=>r.json()).then(setOverview).catch(()=>setError('Connect the RailPulse API to load railway data.'));},[]);
 useEffect(() => {
  fetch(`${API}/api/model-info`)
    .then(r => {
      if (!r.ok) throw new Error('Model info unavailable');
      return r.json();
    })
    .then(setModelInfo)
    .catch(() => console.error('Could not load model information'));
}, []);
useEffect(()=>{if(query.trim().length<1){setTrains([]);return;} const t=setTimeout(()=>fetch(`${API}/api/trains?q=${encodeURIComponent(query)}&limit=12`).then(r=>r.json()).then(setTrains).catch(()=>setTrains([])),250);return()=>clearTimeout(t)},[query]);
 useEffect(()=>{if(tab==='Reports'&&!reports)fetch(`${API}/api/reports`).then(r=>r.json()).then(setReports).catch(()=>setError('Reports are temporarily unavailable.'));},[tab,reports]);
 async function chooseTrain(t:Train){setTrain(t);setJourney(null);setPrediction(null);setQuery(t.label);setTrains([]);setError('');try{const r=await fetch(`${API}/api/trains/${t.train_number}/dates`);if(!r.ok)throw new Error((await r.json()).detail||'No journey dates');const ds=await r.json();setDates(ds);setJourneyDate(ds[ds.length-1]||'');}catch(e:any){setError(e.message)}}
 async function loadJourney(){if(!train||!journeyDate)return;setBusy(true);setError('');setPrediction(null);try{const r=await fetch(`${API}/api/trains/${train.train_number}/journey?journey_date=${journeyDate}`);const j=await r.json();if(!r.ok)throw new Error(j.detail||'Journey unavailable');setJourney(j);}catch(e:any){setError(e.message)}finally{setBusy(false)}}
 async function predict(){if(!train||!journeyDate)return;setBusy(true);setError('');try{const suffix=asOf?`&as_of_pos=${asOf}`:'';const r=await fetch(`${API}/api/trains/${train.train_number}/prediction?journey_date=${journeyDate}${suffix}`);const p=await r.json();if(!r.ok)throw new Error(p.detail||'Prediction unavailable');setPrediction(p);}catch(e:any){setError(e.message)}finally{setBusy(false)}}
 const summary=journey?.summary; const route=journey?.route||[];
 return <main className={dark?'shell dark':'shell'}>
  <aside className="sidebar"><div className="brand"><div className="brandmark"><TrainFront size={23}/></div><div><b>RailPulse</b><small>RAILWAY INTELLIGENCE</small></div></div><div className="navlabel">WORKSPACE</div>{[['Overview',Gauge],['Check your train',Search],['Reports',BarChart3]].map(([name,Icon]:any)=><button key={name} className={`navitem ${tab===(name==='Check your train'?'Train':name)?'active':''}`} onClick={()=>setTab(name==='Check your train'?'Train':name)}><Icon size={18}/>{name}</button>)}<div className="sidebottom"><div className="status"><span className="pulse"/> Historical data mode</div><div className="sidefoot">A railway analytics prototype<br/>Built with RailPulse</div></div></aside>
  <section className="main"><header className="topbar"><div className="crumb">RailPulse <span>/</span> {tab}</div><div className="topright"><span className="datechip"><CalendarDays size={15}/> Historical dataset</span><button className="iconbtn" onClick={()=>setDark(!dark)} aria-label="Toggle theme">{dark?<Sun size={18}/>:<Moon size={18}/>}</button><div className="avatar">RP</div></div></header>
  <div className="content">{tab==='Overview'?<>
   <div className="eyebrow">RAILWAY OPERATIONS · INSIGHTS</div><h1>Good day. Here's your railway overview.</h1><p className="subtitle">Explore train journeys, understand station-level delays and view model-based estimates for upcoming stops.</p>
   <div className="statgrid">{[['Trains',overview?.trains,'Train catalogue'],['Journeys',overview?.journeys,'Recorded journeys'],['Stations',overview?.stations,'Across the network'],['Data coverage',overview?`${overview.from_date} — ${overview.to_date}`:'Loading…','Historical period']].map(([a,b,c],i)=><div className="stat" key={String(a)}><div className="stathead"><span>{a}</span>{[TrainFront,Activity,MapPin,CalendarDays].map((I,j)=>i===j?<I key={j} size={18}/>:null)}</div><strong>{b??'—'}</strong><small>{c}</small></div>)}</div>
  

{modelInfo && (
  <div className="panel" style={{marginTop:20, marginBottom:20}}>
    <div className="eyebrow">SIMULATED MODEL DATA</div>
    <h2>One-year training & independent testing</h2>
    <p className="subtitle">
      The prediction model was trained and evaluated using separate simulated datasets.
    </p>

    <div className="statgrid">
      <div className="stat">
        <div className="stathead"><span>Training period</span></div>
        <strong>365 days</strong>
        <small>{modelInfo.training.period}</small>
      </div>

      <div className="stat">
        <div className="stathead"><span>Training pairs</span></div>
        <strong>{Number(modelInfo.training.pairs_used).toLocaleString('en-IN')}</strong>
        <small>Used for model training</small>
      </div>

      <div className="stat">
        <div className="stathead"><span>Test period</span></div>
        <strong>7 days</strong>
        <small>{modelInfo.testing.period}</small>
      </div>

      <div className="stat">
        <div className="stathead"><span>Test pairs</span></div>
        <strong>{Number(modelInfo.testing.pairs_tested).toLocaleString('en-IN')}</strong>
        <small>Untouched test dataset</small>
      </div>

      <div className="stat">
        <div className="stathead"><span>MAE</span></div>
        <strong>{modelInfo.testing.metrics.mae.toFixed(2)} min</strong>
        <small>Mean absolute error</small>
      </div>

      <div className="stat">
        <div className="stathead"><span>RMSE</span></div>
        <strong>{modelInfo.testing.metrics.rmse.toFixed(2)} min</strong>
        <small>Root mean squared error</small>
      </div>

      <div className="stat">
        <div className="stathead"><span>R² score</span></div>
        <strong>{modelInfo.testing.metrics.r2.toFixed(3)}</strong>
        <small>Test-set score</small>
      </div>
    </div>

    <p className="fineprint">
      Important: Training and testing data are synthetic, not independently
      observed railway operations. These metrics measure performance on
      simulated patterns and do not establish real-world railway accuracy.
    </p>
  </div>
)}

<div className="featuregrid">
<div className="panel searchpanel"><div className="paneltop"><div><div className="eyebrow">TRAIN EXPLORER</div><h2>Find a train journey</h2><p>Search by train number or train name.</p></div><div className="roundicon"><Search/></div></div><div className="searchbox"><Search size={18}/><input value={query} onChange={e=>setQuery(e.target.value)} placeholder="Try 12951 or Rajdhani Express"/>{query&&<button onClick={()=>{setQuery('');setTrain(null)}}>Clear</button>}</div>{trains.length>0&&<div className="suggestions">{trains.map(t=><button key={t.train_number} onClick={()=>chooseTrain(t)}><span className="trainmini"><TrainFront size={17}/></span><span><b>{t.train_number} · {t.train_name}</b><small>{t.category||'Train'} service</small></span><ArrowRight size={16}/></button>)}</div>}{train&&<div className="selectedtrain"><b>{train.train_number} · {train.train_name}</b><div className="datechoose"><select value={journeyDate} onChange={e=>setJourneyDate(e.target.value)}>{dates.map(d=><option key={d} value={d}>{new Date(d+'T00:00:00').toLocaleDateString('en-IN',{day:'2-digit',month:'short',year:'numeric'})}</option>)}</select>
   <button className="primary" onClick={()=>{setTab('Train');loadJourney();}} disabled={busy}>Load journey <ArrowRight size={16}/></button></div></div>}</div>
   <div className="panel sidefeature"><div className="eyebrow">PREDICTIVE ANALYTICS</div><h2>From recorded delay to informed estimates.</h2><p>Use the last station with observed running information as the starting point. Estimates for later stations are chained and may become less certain.</p><div className="featureline"><span><ShieldCheck size={17}/> Evidence-led inputs</span><span><TrendingUp size={17}/> Station-wise estimates</span></div><button className="textlink" onClick={()=>setTab('Train')}>Explore a train <ArrowRight size={16}/></button></div></div>
   <div className="panel lowerpanel"><div><div className="eyebrow">HOW IT WORKS</div><h2>One journey. Three useful views.</h2></div><div className="steps"><div><span>01</span><b>Search</b><small>Choose a train and available journey date.</small></div><div><span>02</span><b>Analyse</b><small>Review scheduled and recorded station timings.</small></div><div><span>03</span><b>Estimate</b><small>Explore upcoming station delay estimates where inputs permit.</small></div></div></div>
  </>:tab==='Train'?<><div className="eyebrow">JOURNEY WORKSPACE</div><h1>Check your train</h1><p className="subtitle">Select a train, inspect its recorded route and explore upcoming delay estimates.</p><div className="panel trainpanel"><div className="searchbox"><Search size={18}/><input value={query} onChange={e=>setQuery(e.target.value)} placeholder="Search train number or name"/>{query&&<button onClick={()=>setQuery('')}>Clear</button>}</div>{trains.length>0&&<div className="suggestions">{trains.map(t=><button key={t.train_number} onClick={()=>chooseTrain(t)}><span className="trainmini"><TrainFront size={17}/></span><span><b>{t.train_number} · {t.train_name}</b><small>{t.category||'Train'} service</small></span><ArrowRight size={16}/></button>)}</div>}{train&&<div className="datechoose spaced"><div><label>Selected train</label><b>{train.train_number} · {train.train_name}</b></div><div><label>Journey date</label><select value={journeyDate} onChange={e=>setJourneyDate(e.target.value)}>{dates.map(d=><option key={d}>{d}</option>)}</select></div><button className="primary" onClick={loadJourney} disabled={busy}>Analyse journey</button></div>}</div>
   {journey&&<><div className="journeytitle"><div><div className="eyebrow">{journey.journey_date}</div><h2>{journey.train_name}</h2><p>{summary?.origin?.[0]||'Origin'} <ArrowRight size={14}/> {summary?.destination?.[0]||'Destination'}</p></div><div className="metrics"><div><b>{summary?.stations??'—'}</b><small>Stops</small></div><div><b>{summary?.recorded_stations??'—'}</b><small>Recorded</small></div><div><b>{summary?.max_delay_min==null?'—':`${Math.round(summary.max_delay_min)} min`}</b><small>Peak delay</small></div></div></div>
    <div className="panel"><div className="panelheading"><div><div className="eyebrow">ROUTE TIMELINE</div><h2>Station-by-station journey</h2></div><span className="legend"><i/> Scheduled <i className="actualdot"/> Recorded</span></div><div className="route">{route.map((r:any,i:number)=><div className="stop" key={`${r.seq}-${r.station_code}`}><div className="rail"><span className={r.recorded?'dot recorded':'dot'} />{i<route.length-1&&<span className="line"/>}</div><div className="stopbody"><div className="stopname"><b>{r.station_name||r.station_code}</b><small>{r.station_code} · {r.role}</small></div><div className="stopdata"><span><small>Scheduled</small>{time(r.scheduled_arrival)}</span><span><small>Actual</small>{time(r.actual_arrival)}</span><span className={r.observed_delay>0?'late':''}><small>Delay</small>{r.observed_delay==null?'—':`${Math.round(r.observed_delay)} min`}</span></div></div></div>)}</div></div>
    <div className="panel predictpanel"><div><div className="eyebrow">MODEL ESTIMATES</div><h2>Explore upcoming delay</h2><p>Choose a station with a recorded delay to begin the prediction.</p></div><div className="datechoose"><select value={asOf} onChange={e=>setAsOf(e.target.value)}><option value="">Use latest eligible recorded station</option>{route.filter((r:any)=>r.recorded&&r.role!=='Destination').map((r:any)=><option key={r.seq} value={r.route_pos??r.seq}>{r.station_name||r.station_code}</option>)}</select><button className="primary" onClick={predict} disabled={busy}>{busy?'Working…':'Predict upcoming stops'} <ArrowRight size={16}/></button></div>{prediction&&<div className="predictionresult">{prediction.status!=='ok'?<p className="notice">{prediction.reason}</p>:<><div className="resulthead"><b>Upcoming station estimates</b><span>Starting from {prediction.as_of?.station_name||'recorded station'}</span></div>{prediction.upcoming && prediction.upcoming.length > 0 && (
  <div className="panel chartpanel" style={{marginTop:20}}>
    <div className="eyebrow">PREDICTIVE TREND</div>
    <h2>Expected delay across upcoming stations</h2>
    <ResponsiveContainer width="100%" height={280}>
      <LineChart
        data={prediction.upcoming}
        margin={{top:15,right:20,left:5,bottom:45}}
      >
        <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--grid)" />
        <XAxis
          dataKey="station_name"
          angle={-25}
          textAnchor="end"
          interval={0}
          height={65}
          tick={{fill:'var(--muted)',fontSize:11}}
        />
        <YAxis
          tick={{fill:'var(--muted)',fontSize:11}}
          label={{value:'Delay (minutes)',angle:-90,position:'insideLeft'}}
        />
        <Tooltip />
        <Line
          type="monotone"
          dataKey="predicted_delay_min"
          name="Predicted delay"
          stroke="#27866f"
          strokeWidth={3}
          dot={{r:4}}
          activeDot={{r:6}}
        />
      </LineChart>
    </ResponsiveContainer>
    <small>Model-estimated arrival delay at each upcoming station.</small>
  </div>
)}<div className="tablewrap"><table><thead><tr><th>Station</th><th>Scheduled</th><th>Estimated arrival</th><th>Estimated delay</th><th>Alert</th></tr></thead><tbody>{prediction.upcoming?.map((p:any,i:number)=><tr key={i}><td><b>{p.station_name}</b><small>{p.station_code}</small></td><td>{time(p.scheduled_arrival)}</td><td>{time(p.predicted_arrival)}</td><td>{p.predicted_delay_min==null?'—':`${Math.round(p.predicted_delay_min)} min`}</td>
<td>
  {p.predicted_delay_min == null ? '—' :
   p.predicted_delay_min >= 60 ?
   <span className="alertpill">⚑ High delay</span> :
   p.predicted_delay_min >= 15 ?
   '⚑ Monitor' :
   '✓ Low delay'}
</td></tr>)}</tbody></table></div><p className="fineprint">The first estimate uses recorded running information. Later estimates are chained predictions and may become less reliable.</p></>}</div>}</div></>}
  </>:<><div className="eyebrow">NETWORK PERFORMANCE</div><h1>Delay reports</h1><p className="subtitle">A concise view of recorded arrival delays across the available historical journeys.</p>{reports&&<><div className="reportgrid"><div className="panel chartpanel"><div className="eyebrow">BY TRAIN CATEGORY</div><h2>Average recorded delay</h2><ResponsiveContainer width="100%" height={280}><BarChart data={reports.category} margin={{top:12,right:12,left:0,bottom:4}}><CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--grid)"/><XAxis dataKey="category" tick={{fill:'var(--muted)',fontSize:12}} axisLine={false} tickLine={false}/><YAxis tick={{fill:'var(--muted)',fontSize:12}} axisLine={false} tickLine={false}/><Tooltip/><Bar dataKey="average_delay_min" fill="#27866f" radius={[6,6,0,0]}/></BarChart></ResponsiveContainer><small>Average minutes of recorded arrival delay.</small></div><div className="panel chartpanel"><div className="eyebrow">STATION PATTERNS</div><h2>Stations with higher average delays</h2><ResponsiveContainer width="100%" height={310}><BarChart data={reports.stations} layout="vertical" margin={{top:8,right:18,left:20,bottom:4}}><CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="var(--grid)"/><XAxis type="number" tick={{fill:'var(--muted)',fontSize:11}} axisLine={false} tickLine={false}/><YAxis type="category" dataKey="station_name" width={95} tick={{fill:'var(--muted)',fontSize:11}} axisLine={false} tickLine={false}/><Tooltip/><Bar dataKey="average_delay_min" fill="#c58b42" radius={[0,6,6,0]}/></BarChart></ResponsiveContainer><small>Stations shown have at least five recorded arrivals.</small></div></div><p className="fineprint">Based on {Number(reports.sample_size).toLocaleString('en-IN')} recorded station arrivals. Historical patterns do not represent live running status.</p></>}</>}
   {error&&<div className="errorbox">{error}</div>}
   <footer>RailPulse <span>·</span> Historical railway analytics and delay estimation</footer>
  </div></section>
 </main>
}
