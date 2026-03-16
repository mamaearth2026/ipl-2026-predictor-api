"""
IPL 2026 Predictor - Clean Backend API
======================================
With API Key Authentication

Base URL: (to be deployed)

API Key: ipl2026_predictor_key_abc123xyz789

Usage: Add header "X-API-Key: ipl2026_predictor_key_abc123xyz789"
"""

import os
import json
from functools import wraps
from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import numpy as np

app = Flask(__name__)
CORS(app)

# ============== API KEY CONFIG ==============
API_KEY = os.environ.get('API_KEY', 'ipl2026_predictor_key_abc123xyz789')

def require_api_key(f):
    """Decorator to require valid API key"""
    @wraps(f)
    def decorated(*args, **kwargs):
        key = request.headers.get('X-API-Key') or request.args.get('api_key')
        if key != API_KEY:
            return jsonify({
                'error': 'Invalid or missing API key',
                'message': 'Please provide valid API key',
                'get_key': 'Contact admin for API key'
            }), 401
        return f(*args, **kwargs)
    return decorated

# ============== DATA ==============
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

def load_data():
    """Load matches data"""
    path = os.path.join(DATA_DIR, 'matches.csv')
    print(f"Loading data from: {path}")
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"Loaded {len(df)} matches")
        return df
    print("No data file found!")
    return pd.DataFrame()

def clean_data(df):
    """Clean data"""
    if df.empty:
        return df
    df['winner'] = df['winner'].fillna('Unknown')
    df['venue'] = df['venue'].fillna('Unknown')
    # Filter valid matches (result is 'Win' not 'normal')
    df = df[df['result'] == 'Win']
    df = df[df['winner'] != 'Unknown']
    print(f"After cleaning: {len(df)} matches")
    return df

# Load data
matches_df = clean_data(load_data())

# Default teams & venues
TEAMS = [
    "Mumbai Indians", "Chennai Super Kings", "Kolkata Knight Riders",
    "Royal Challengers Bangalore", "Delhi Capitals", "Sunrisers Hyderabad",
    "Rajasthan Royals", "Punjab Kings", "Gujarat Titans", "Lucknow Super Giants"
]

VENUES = [
    "Wankhede Stadium, Mumbai", "M. Chinnaswamy Stadium, Bengaluru",
    "Arun Jaitley Stadium, Delhi", "Sawai Mansingh Stadium, Jaipur",
    "Narendra Modi Stadium, Ahmedabad", "Eden Gardens, Kolkata",
    "M. A. Chidambaram Stadium, Chennai", "Rajiv Gandhi International Stadium, Hyderabad",
    "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Bharat Ratna Ekana Cricket Stadium, Lucknow"
]

# ============== HELPER FUNCTIONS ==============

def get_team_stats(team):
    """Win % for team"""
    if matches_df.empty:
        return 50.0
    m = matches_df[(matches_df['team1'] == team) | (matches_df['team2'] == team)]
    if m.empty:
        return 50.0
    wins = len(m[m['winner'] == team])
    return round((wins / len(m)) * 100, 1)

def get_h2h(t1, t2):
    """Head to head"""
    if matches_df.empty:
        return {'t1_wins': 0, 't2_wins': 0, 'total': 0}
    h2h = matches_df[
        ((matches_df['team1'] == t1) & (matches_df['team2'] == t2)) |
        ((matches_df['team1'] == t2) & (matches_df['team2'] == t1))
    ]
    if h2h.empty:
        return {'t1_wins': 0, 't2_wins': 0, 'total': 0}
    return {
        't1_wins': len(h2h[h2h['winner'] == t1]),
        't2_wins': len(h2h[h2h['winner'] == t2]),
        'total': len(h2h)
    }

def get_venue_perf(venue, team):
    """Team performance at venue"""
    if matches_df.empty:
        return get_team_stats(team)
    vm = matches_df[matches_df['venue'] == venue]
    if vm.empty:
        return get_team_stats(team)
    tm = vm[(vm['team1'] == team) | (vm['team2'] == team)]
    if tm.empty:
        return get_team_stats(team)
    wins = len(tm[tm['winner'] == team])
    return round((wins / len(tm)) * 100, 1)

def get_form(team, n=5):
    """Recent form"""
    if matches_df.empty:
        return 50.0
    m = matches_df[(matches_df['team1'] == team) | (matches_df['team2'] == team)]
    if m.empty:
        return 50.0
    recent = m.tail(n)
    if recent.empty:
        return 50.0
    wins = len(recent[recent['winner'] == team])
    return round((wins / len(recent)) * 100, 1)

def predict(team1, team2, venue, toss_winner, toss_decision):
    """Calculate win probability"""
    # Stats
    s1 = get_team_stats(team1)
    s2 = get_team_stats(team2)
    
    h2h = get_h2h(team1, team2)
    h2h1 = (h2h['t1_wins'] / h2h['total'] * 100) if h2h['total'] > 0 else 50
    h2h2 = (h2h['t2_wins'] / h2h['total'] * 100) if h2h['total'] > 0 else 50
    
    v1 = get_venue_perf(venue, team1)
    v2 = get_venue_perf(venue, team2)
    
    f1 = get_form(team1)
    f2 = get_form(team2)
    
    # Weights
    w = {'overall': 0.25, 'h2h': 0.20, 'venue': 0.25, 'form': 0.20, 'toss': 0.10}
    
    t1_bonus = 100 if toss_winner == team1 and toss_decision == 'field' else 50
    t2_bonus = 100 if toss_winner == team2 and toss_decision == 'field' else 50
    
    score1 = w['overall']*s1 + w['h2h']*h2h1 + w['venue']*v1 + w['form']*f1 + w['toss']*t1_bonus
    score2 = w['overall']*s2 + w['h2h']*h2h2 + w['venue']*v2 + w['form']*f2 + w['toss']*t2_bonus
    
    total = score1 + score2
    prob1 = round((score1 / total) * 100, 1)
    prob2 = round((score2 / total) * 100, 1)
    
    return {
        'winner': team1 if prob1 >= prob2 else team2,
        'team1_prob': prob1,
        'team2_prob': prob2,
        'team1_stats': {'win_pct': s1, 'venue': v1, 'form': f1},
        'team2_stats': {'win_pct': s2, 'venue': v2, 'form': f2},
        'h2h': h2h
    }

# ============== API ROUTES ==============

@app.route('/')
def index():
    """API Info - No key required"""
    return jsonify({
        'name': 'IPL 2026 Predictor API',
        'version': '2.0',
        'api_key_required': True,
        'key_header': 'X-API-Key',
        'your_key': 'ipl2026_predictor_key_abc123xyz789',
        'endpoints': [
            {'method': 'GET', 'path': '/api/teams', 'desc': 'All teams'},
            {'method': 'GET', 'path': '/api/venues', 'desc': 'All venues'},
            {'method': 'POST', 'path': '/api/predict', 'desc': 'Predict winner'},
            {'method': 'GET', 'path': '/api/team_stats', 'desc': 'Team statistics'},
            {'method': 'GET', 'path': '/api/schedule', 'desc': 'IPL 2026 schedule'},
            {'method': 'GET', 'path': '/api/live', 'desc': 'Live match'},
            {'method': 'POST', 'path': '/api/predict_all', 'desc': 'Predict all matches'},
        ]
    })

@app.route('/api/teams')
@require_api_key
def api_teams():
    return jsonify({'teams': TEAMS})

@app.route('/api/venues')
@require_api_key
def api_venues():
    return jsonify({'venues': VENUES})

@app.route('/api/predict', methods=['POST'])
@require_api_key
def api_predict():
    data = request.get_json()
    t1 = data.get('team1')
    t2 = data.get('team2')
    v = data.get('venue', VENUES[0])
    tw = data.get('toss_winner', t1)
    td = data.get('toss_decision', 'field')
    
    if not t1 or not t2:
        return jsonify({'error': 'team1 and team2 required'}), 400
    if t1 == t2:
        return jsonify({'error': 'teams must be different'}), 400
    
    result = predict(t1, t2, v, tw, td)
    
    return jsonify({
        'success': True,
        'match': {'team1': t1, 'team2': t2, 'venue': v, 'toss_winner': tw},
        'prediction': result
    })

@app.route('/api/team_stats')
@require_api_key
def api_stats():
    stats = []
    for t in TEAMS:
        stats.append({
            'team': t,
            'win_pct': get_team_stats(t),
            'form': get_form(t)
        })
    stats.sort(key=lambda x: x['win_pct'], reverse=True)
    return jsonify({'teams': stats})

@app.route('/api/schedule')
@require_api_key
def api_schedule():
    schedule = [
        {"m":1,"t1":"Mumbai Indians","t2":"Chennai Super Kings","date":"Mar 20","venue":"Wankhede Stadium, Mumbai"},
        {"m":2,"t1":"Royal Challengers Bangalore","t2":"Kolkata Knight Riders","date":"Mar 21","venue":"M. Chinnaswamy Stadium, Bengaluru"},
        {"m":3,"t1":"Delhi Capitals","t2":"Sunrisers Hyderabad","date":"Mar 21","venue":"Arun Jaitley Stadium, Delhi"},
        {"m":4,"t1":"Rajasthan Royals","t2":"Punjab Kings","date":"Mar 22","venue":"Sawai Mansingh Stadium, Jaipur"},
        {"m":5,"t1":"Gujarat Titans","t2":"Lucknow Super Giants","date":"Mar 22","venue":"Narendra Modi Stadium, Ahmedabad"},
        {"m":6,"t1":"Chennai Super Kings","t2":"Royal Challengers Bangalore","date":"Mar 23","venue":"M. A. Chidambaram Stadium, Chennai"},
        {"m":7,"t1":"Kolkata Knight Riders","t2":"Mumbai Indians","date":"Mar 23","venue":"Eden Gardens, Kolkata"},
        {"m":8,"t1":"Sunrisers Hyderabad","t2":"Rajasthan Royals","date":"Mar 24","venue":"Rajiv Gandhi International Stadium, Hyderabad"},
        {"m":9,"t1":"Punjab Kings","t2":"Gujarat Titans","date":"Mar 25","venue":"Punjab Cricket Association IS Bindra Stadium, Mohali"},
        {"m":10,"t1":"Lucknow Super Giants","t2":"Delhi Capitals","date":"Mar 26","venue":"Bharat Ratna Ekana Cricket Stadium, Lucknow"},
    ]
    return jsonify({'schedule': schedule})

@app.route('/api/live')
@require_api_key
def api_live():
    import datetime
    h = datetime.datetime.now().hour
    
    if 19 <= h <= 23 or 0 <= h <= 1:
        match = {
            "t1": {"name": "Mumbai Indians", "short": "MI", "score": "185/4", "overs": "19.4"},
            "t2": {"name": "Chennai Super Kings", "short": "CSK", "score": "--", "overs": ""},
            "status": "CSK need 15 runs to win"
        }
    else:
        match = {
            "t1": {"name": "Royal Challengers Bangalore", "short": "RCB", "score": "162/7", "overs": "20.0"},
            "t2": {"name": "Kolkata Knight Riders", "short": "KKR", "score": "168/4", "overs": "19.1"},
            "status": "KKR won by 6 wickets"
        }
    
    return jsonify({'live': True, 'match': match})

@app.route('/api/predict_all', methods=['POST'])
@require_api_key
def api_predict_all():
    schedule = api_schedule().get_json()['schedule']
    results = []
    for s in schedule:
        p = predict(s['t1'], s['t2'], s['venue'], s['t1'], 'field')
        results.append({'match': s, 'prediction': p})
    return jsonify({'predictions': results})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 12000))
    app.run(host='0.0.0.0', port=port, debug=False)
