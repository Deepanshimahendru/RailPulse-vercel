"""FastAPI adapter for the existing RailPulse Python services."""
from __future__ import annotations
import sys
from pathlib import Path
from datetime import date
from functools import lru_cache
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from src.services import train_service, route_service, prediction_service as ps
from src.analytics import historical_analysis as ha

app = FastAPI(title="RailPulse API", version="1.0.0", description="RailPulse historical railway analytics and delay prediction API")
origins = [x.strip() for x in __import__('os').getenv('CORS_ORIGINS', '*').split(',')]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@lru_cache(maxsize=1)
def data():
    try:
        return train_service.load_historical()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"RailPulse data could not be loaded: {exc}")

@lru_cache(maxsize=1)
def bundle():
    try:
        return ps.load_bundle()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Prediction model could not be loaded: {exc}")

def safe(v):
    if isinstance(v, (list, dict)): return v
    if pd.isna(v): return None
    if hasattr(v, 'isoformat'): return v.isoformat()
    if hasattr(v, 'item'): return v.item()
    return v

def records(frame):
    return [{k: safe(v) for k, v in row.items()} for row in frame.to_dict(orient='records')]

@app.get('/health')
def health():
    return {"status":"ok", "service":"RailPulse API"}

@app.get('/api/overview')
def overview():
    stops = data()['stops']
    dates = pd.to_datetime(stops['start_date'])
    return {"trains":int(stops.train_number.nunique()), "journeys":int(stops[['train_number','start_date']].drop_duplicates().shape[0]), "stations":int(stops.station_code.nunique()), "from_date":dates.min().date().isoformat(), "to_date":dates.max().date().isoformat(), "mode":"Historical demonstration data"}

@app.get('/api/trains')
def trains(q: str = Query(default='', max_length=80), limit: int = Query(default=20, ge=1, le=100)):
    catalog = train_service.search_catalog(data()['catalog'], q).head(limit)
    return records(catalog[['train_number','train_name','category','label']])

@app.get('/api/trains/{train_number}/dates')
def dates(train_number: str):
    vals = train_service.journey_dates(data()['stops'], train_number)
    if not vals: raise HTTPException(404, 'No historical journeys found for this train.')
    return [pd.Timestamp(v).date().isoformat() for v in vals]

@app.get('/api/trains/{train_number}/journey')
def journey(train_number: str, journey_date: date):
    d = data(); day = pd.Timestamp(journey_date)
    j = train_service.get_journey(d['stops'], train_number, day)
    if j.empty: raise HTTPException(404, 'No journey found for this train and date.')
    route = route_service.build_route_table(j)
    summary = route_service.route_summary(route)
    cols = ['seq','route_pos','station_code','station_name','role','scheduled_arrival','scheduled_departure','actual_arrival','actual_departure','observed_delay','recorded','stop_label']
    keep = [c for c in cols if c in route.columns]
    return {"train_number":train_number,"train_name":train_service.journey_title(j),"journey_date":day.date().isoformat(),"summary":summary,"route":records(route[keep])}

@app.get('/api/trains/{train_number}/prediction')
def prediction(train_number: str, journey_date: date, as_of_pos: Optional[int] = None):
    d=data(); j=train_service.get_journey(d['stops'],train_number,pd.Timestamp(journey_date))
    if j.empty: raise HTTPException(404,'No journey found for this train and date.')
    result=ps.predict_journey(j,bundle(),as_of_pos=as_of_pos,source='historical_replay',weather_source='archive_observed',station_profile=d['profile'],history_days=d['history_days'],include_hindsight=True)
    if result.status != 'ok': return {"status":"unavailable","reason":result.reason}
    cols=['station_name','station_code','scheduled_arrival','predicted_arrival','predicted_delay_min','has_alert','alerts','recorded_actual_delay_min']
    return {"status":"ok","as_of":result.as_of,"notes":result.notes,"upcoming":records(result.upcoming[[c for c in cols if c in result.upcoming.columns]])}

@app.get('/api/reports')
def reports():
    stops=data()['stops']
    valid=stops[stops.route_pos.notna() & ~stops.is_origin.astype(bool) & stops.arrival_delay_min.notna()].copy()
    cats=valid.groupby('category',dropna=False).arrival_delay_min.mean().sort_values(ascending=False).reset_index()
    stations=valid.groupby(['station_code','station_name'],dropna=False).arrival_delay_min.agg(['mean','count']).reset_index()
    stations=stations[stations['count']>=5].sort_values('mean',ascending=False).head(12)
    return {"category":records(cats.rename(columns={'arrival_delay_min':'average_delay_min'})),"stations":records(stations.rename(columns={'mean':'average_delay_min','count':'recorded_arrivals'})),"sample_size":len(valid)}
