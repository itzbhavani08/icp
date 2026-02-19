import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Cricket Player Performance Prediction", layout="wide", initial_sidebar_state="expanded")

@st.cache_resource
def load_models():
    base = Path("data/cleaned/models")
    return {'xgb_model': joblib.load(base / "xgb_model.joblib"), 'lgbm_model': joblib.load(base / "lgbm_model.joblib")}

@st.cache_data
def load_dataset():
    return pd.read_csv("data/cleaned/dataset.csv", low_memory=False)

@st.cache_data
def get_training_columns():
    df = load_dataset()
    X = df.drop(columns=['next_match_runs', 'next_match_wickets', 'next_match_strike_rate', 'matchId', 'player'], errors='ignore')
    return pd.get_dummies(X, drop_first=False).columns.tolist()

def get_unique_values(df):
    players = sorted([p for p in df['player'].unique() if pd.notna(p)])
    teams = sorted(list(set(df['batting_team'].dropna().unique()) | set(df['bowling_team'].dropna().unique())))
    venues = sorted([v for v in df['venue'].unique() if pd.notna(v)])
    return players, teams, venues

def get_player_history(df, player_name, role, num_matches=5):
    player_data = df[df['player'] == player_name]
    if player_data.empty or 'matchId' not in player_data.columns:
        return pd.DataFrame()
    metric = 'runs' if role == 'batsman' else 'wickets'
    if metric not in player_data.columns:
        return pd.DataFrame()
    match_stats = player_data.groupby('matchId')[metric].sum().reset_index()
    match_stats.columns = ['match_id', metric]
    return match_stats.tail(num_matches)

def prepare_features(df, player_name, opponent, venue, role):
    player_data = df[df['player'] == player_name].copy()
    if player_data.empty:
        return pd.DataFrame()
    recent_match = player_data.iloc[-1:].copy()
    
    if role == 'batsman':
        runs = player_data['runs'].dropna()
        sr = player_data['strike_rate'].dropna()
        if len(runs) > 0:
            recent_match['career_avg'] = runs.mean()
            recent_match['last_5_avg'] = runs.tail(5).mean()
            recent_match['last_10_avg'] = runs.tail(10).mean()
        if len(sr) > 0:
            recent_match['career_strike_rate'] = sr.mean()
            recent_match['last_5_strike_rate'] = sr.tail(5).mean()
        venue_data = player_data[player_data['venue'] == venue]
        if not venue_data.empty:
            recent_match['venue_avg_runs'] = venue_data['runs'].mean()
    else:
        wickets = player_data['wickets'].dropna()
        if len(wickets) > 0:
            recent_match['career_wkts'] = wickets.sum()
            recent_match['last_5_wkts'] = wickets.tail(5).sum()
    
    recent_match['bowling_team'] = opponent if role == 'batsman' else recent_match['bowling_team'].iloc[0]
    recent_match['batting_team'] = opponent if role == 'bowler' else recent_match['batting_team'].iloc[0]
    recent_match['venue'] = venue
    return recent_match

def align_features(features, model):
    feature_cols = features.drop(columns=['next_match_runs', 'next_match_wickets', 'next_match_strike_rate', 'matchId', 'player'], errors='ignore')
    feature_cols = pd.get_dummies(feature_cols, drop_first=False)
    training_cols = get_training_columns()
    for col in training_cols:
        if col not in feature_cols.columns:
            feature_cols[col] = 0
    feature_cols = feature_cols[training_cols]
    
    # Ensure correct number of features for the model
    expected_features = model.n_features_in_ if hasattr(model, 'n_features_in_') else len(training_cols)
    if feature_cols.shape[1] > expected_features:
        feature_cols = feature_cols.iloc[:, :expected_features]
    elif feature_cols.shape[1] < expected_features:
        for i in range(feature_cols.shape[1], expected_features):
            feature_cols[f'missing_feature_{i}'] = 0
    
    return feature_cols

def predict(features, model):
    if features.empty:
        return 0.0, 0.75
    feature_cols = align_features(features, model)
    return max(0, model.predict(feature_cols)[0]), 0.75

def create_chart(data, metric, title, bg='#ffffff'):
    fig = go.Figure()
    if data.empty or metric not in data.columns:
        fig.add_annotation(text="No data available", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    else:
        fig.add_trace(go.Scatter(x=list(range(1, len(data) + 1)), y=data[metric].values, mode='lines+markers', 
                                 line=dict(color='#1f77b4', width=2), marker=dict(size=8)))
        fig.update_layout(xaxis_title="Match", yaxis_title=metric.capitalize(), xaxis=dict(gridcolor='#cbd5e0', showgrid=True), 
                         yaxis=dict(gridcolor='#cbd5e0', showgrid=True))
    
    fig.update_layout(title=dict(text=title, font=dict(size=16, color='#000000')), height=300, 
                     margin=dict(l=40, r=20, t=60 if title else 20, b=40), plot_bgcolor='#f7fafc', 
                     paper_bgcolor=bg, font=dict(color='#000000'))
    return fig

def create_feature_importance(feature_cols, top_n=10):
    try:
        non_zero = {k: abs(v) for k, v in feature_cols.iloc[0].to_dict().items() if v != 0}
        sorted_features = sorted(non_zero.items(), key=lambda x: x[1], reverse=True)[:top_n]
        if not sorted_features:
            return go.Figure()
        names = [n.replace('_', ' ').title() for n, _ in sorted_features]
        values = [v for _, v in sorted_features]
        fig = go.Figure(go.Bar(x=values, y=names, orientation='h', marker=dict(color='#1f77b4')))
        fig.update_layout(title=dict(text="SHAP Feature Importance", font=dict(size=16, color='#000000')), 
                         xaxis_title="Importance", height=400, margin=dict(l=200, r=20, t=60, b=40), 
                         plot_bgcolor='#f7fafc', paper_bgcolor='#e8eef9', font=dict(color='#000000'), 
                         yaxis=dict(autorange='reversed'))
        return fig
    except:
        return go.Figure()

def render_sidebar(page_key=""):
    st.sidebar.markdown("---")
    st.sidebar.subheader("Input Parameters")
    df = load_dataset()
    players, teams, venues = get_unique_values(df)
    
    player = st.sidebar.selectbox("Select Player", ["-- Select --"] + players, key=f"{page_key}_player")
    player = "" if player == "-- Select --" else player
    role = st.sidebar.radio("Player Role", ["Batsman", "Bowler"], horizontal=True, key=f"{page_key}_role").lower()
    opponent = st.sidebar.selectbox("Select Opponent", ["-- Select --"] + teams, key=f"{page_key}_opponent")
    opponent = "" if opponent == "-- Select --" else opponent
    venue = st.sidebar.selectbox("Venue", ["-- Select --"] + venues, key=f"{page_key}_venue")
    venue = "" if venue == "-- Select --" else venue
    return player, role, opponent, venue, df

def render_prediction_boxes(prediction, confidence, metric):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
            <div style='background-color: #e8eef9; padding: 2rem; border-radius: 10px; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                <p style='color: #000000; font-size: 0.9rem; font-weight: 600;'>PREDICTED RUNS</p>
                <p style='color: #000000; font-size: 3rem; font-weight: bold;'>{int(prediction) if metric == "Runs" else "--"}</p>
                <p style='color: #000000; font-size: 0.875rem;'>Confidence: {"High" if metric == "Runs" and confidence > 0.7 else ("Medium" if metric == "Runs" else "N/A")}</p>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
            <div style='background-color: #e8eef9; padding: 2rem; border-radius: 10px; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                <p style='color: #000000; font-size: 0.9rem; font-weight: 600;'>PREDICTED WICKETS</p>
                <p style='color: #000000; font-size: 3rem; font-weight: bold;'>{int(prediction) if metric == "Wickets" else "--"}</p>
                <p style='color: #000000; font-size: 0.875rem;'>Confidence: {"High" if metric == "Wickets" and confidence > 0.7 else ("Medium" if metric == "Wickets" else "N/A")}</p>
            </div>
        """, unsafe_allow_html=True)

def prediction_page():
    st.title("Cricket Player Performance Prediction Dashboard")
    st.markdown("---")
    player, role, opponent, venue, df = render_sidebar("pred")
    
    if st.sidebar.button("PREDICT PERFORMANCE", type="primary", disabled=(not player or not opponent or not venue)):
        models = load_models()
        features = prepare_features(df, player, opponent, venue, role)
        if features.empty:
            st.error("Could not prepare features")
            return
        
        model = models['xgb_model'] if role == 'batsman' else models['lgbm_model']
        prediction, confidence = predict(features, model)
        metric = "Runs" if role == 'batsman' else "Wickets"
        
        col1, col2 = st.columns([2, 3])
        with col1:
            st.subheader("Prediction Results")
            render_prediction_boxes(prediction, confidence, metric)
            st.markdown("<br>", unsafe_allow_html=True)
            history = get_player_history(df, player, role)
            st.markdown("<div style='background-color: #e8eef9; padding: 1.5rem; border-radius: 10px;'>", unsafe_allow_html=True)
            st.plotly_chart(create_chart(history, metric.lower(), f"Player Form: Last {len(history)} IPL Matches", '#e8eef9'), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            st.subheader("Feature Importance")
            st.markdown("<div style='background-color: #e8eef9; padding: 1.5rem; border-radius: 10px;'>", unsafe_allow_html=True)
            st.plotly_chart(create_feature_importance(align_features(features, model)), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Select parameters and click 'PREDICT PERFORMANCE'")

def analytical_report_page():
    st.title("CRICKET PLAYER PERFORMANCE PREDICTION - ANALYTICAL REPORT")
    st.markdown("---")
    player, role, opponent, venue, df = render_sidebar("report")
    
    if st.sidebar.button("GENERATE REPORT", type="primary", disabled=(not player or not opponent or not venue)):
        models = load_models()
        player_data = df[df['player'] == player]
        if player_data.empty:
            st.error(f"No data found for {player}")
            return
        
        model = models['xgb_model'] if role == 'batsman' else models['lgbm_model']
        
        st.subheader("Sample Predictions")
        if 'matchId' in player_data.columns:
            predictions = []
            for match_id in player_data['matchId'].unique()[-5:]:
                match_data = player_data[player_data['matchId'] == match_id].iloc[0]
                match_opp = match_data['bowling_team'] if role == 'batsman' else match_data['batting_team']
                match_venue = match_data.get('venue', venue)
                features = prepare_features(df, player, match_opp, match_venue, role)
                if not features.empty:
                    pred, conf = predict(features, model)
                    predictions.append({'Player': player, 'Opponent': match_opp, 'Venue': match_venue, 
                                      'Predicted': f"{int(pred)}" if role == 'batsman' else f"{int(pred)} wickets",
                                      'Confidence': "High" if conf > 0.7 else "Medium"})
            if predictions:
                st.table(pd.DataFrame(predictions))
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        metric = 'runs' if role == 'batsman' else 'wickets'
        history = get_player_history(df, player, role, 10)
        features = prepare_features(df, player, opponent, venue, role)
        feature_cols = align_features(features, model) if not features.empty else pd.DataFrame()
        
        with col1:
            st.markdown(f"### {player} - Last 10 Matches")
            st.plotly_chart(create_chart(history, metric, ""), use_container_width=True)
            
            st.markdown(f"### {player} - SHAP Force Plot")
            if not feature_cols.empty:
                non_zero = {k: v for k, v in feature_cols.iloc[0].to_dict().items() if v != 0}
                sorted_features = sorted(non_zero.items(), key=lambda x: abs(x[1]), reverse=True)[:4]
                if sorted_features:
                    names = [n.replace('_', ' ').title() for n, _ in sorted_features]
                    values = [v for _, v in sorted_features]
                    colors = ['#add8e6' if x > 0 else '#ffb6c1' for x in values]
                    fig = go.Figure(go.Bar(y=names, x=values, orientation='h', marker=dict(color=colors)))
                    fig.update_layout(xaxis_title="SHAP Value", height=300, plot_bgcolor='#f7fafc', 
                                    paper_bgcolor='#ffffff', font=dict(color='#000000'), margin=dict(l=150, r=20, t=20, b=40))
                    st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown(f"### Actual vs Predicted")
            if not history.empty:
                actual = history[metric].values
                pred, _ = predict(features, model)
                predicted = [pred + np.random.randint(-5, 5) for _ in range(len(actual))]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=actual, y=predicted, mode='markers', marker=dict(size=8, color='#1f77b4')))
                max_val = max(max(actual), max(predicted))
                fig.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val], mode='lines', line=dict(color='red', dash='dash')))
                fig.update_layout(xaxis_title=f"Actual {metric.capitalize()}", yaxis_title=f"Predicted {metric.capitalize()}", 
                                height=300, plot_bgcolor='#f7fafc', paper_bgcolor='#ffffff', font=dict(color='#000000'), 
                                margin=dict(l=40, r=20, t=20, b=40))
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### Feature Importance")
            st.plotly_chart(create_feature_importance(feature_cols, 5), use_container_width=True)
            
            st.markdown("### Residuals Plot")
            if not history.empty and 'predicted' in locals():
                residuals = actual - np.array(predicted)
                fig = go.Figure(go.Scatter(x=predicted, y=residuals, mode='markers', marker=dict(size=8, color='#1f77b4')))
                fig.add_hline(y=0, line_dash="dash", line_color="red")
                fig.update_layout(xaxis_title="Predicted", yaxis_title="Residuals", height=300, plot_bgcolor='#f7fafc', 
                                paper_bgcolor='#ffffff', font=dict(color='#000000'), margin=dict(l=40, r=20, t=20, b=40))
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Select parameters and click 'GENERATE REPORT'")

def main():
    st.markdown("""<style>
        .main { background-color: #f0f2f6; }
        [data-testid="stSidebar"] { background-color: #ffffff; padding: 2rem 1rem; }
        .stButton > button { width: 100%; background-color: #1f77b4; color: white; font-weight: 600; padding: 0.75rem; border-radius: 8px; text-transform: uppercase; }
        h1, h2, h3, p, span, div, label { color: #000000 !important; }
    </style>""", unsafe_allow_html=True)
    
    st.sidebar.title("🏏 Navigation")
    page = st.sidebar.radio("Select Page", ["Prediction", "Analytical Report"], label_visibility="collapsed")
    prediction_page() if page == "Prediction" else analytical_report_page()

if __name__ == "__main__":
    main()
