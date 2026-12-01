"""Streamlit dashboard.

Run from the repository root:
    python -m streamlit run dashboard/app.py

Data sources (proposed, not finalized):
    data/clean/clean_stops.parquet/       - historical analysis
    FastAPI GET /predictions              - live predictions (PROPOSED API contract)
    data/model/metrics.json              - model metrics
    data/model/test_predictions.parquet/ - test set predictions

The dashboard displays received predictions; it does not generate them.
"""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CLEAN_STOPS = ROOT / "data" / "clean" / "clean_stops.parquet"
# Proposed integration contracts (not finalized)
# FastAPI should return a JSON array of prediction objects from GET /predictions.
# Set FASTAPI_URL to the backend address (e.g. http://fastapi:8000 in Docker).
FASTAPI_URL = os.getenv("FASTAPI_URL", "http://localhost:8000").rstrip("/")
MODEL_METRICS = ROOT / "data" / "model" / "metrics.json"
TEST_PREDICTIONS = ROOT / "data" / "model" / "test_predictions.parquet"

ANALYSIS_COLUMNS = [
    "service_date", "route_id", "stop_name", "scheduled_arrival",
    "arrival_delay_min", "departure_delay_min", "trip_status",
    "stop_status", "delay_source",
]

st.set_page_config(page_title="TrainDelays", page_icon="🚆", layout="wide", initial_sidebar_state="collapsed")
st.title("🚆 TrainDelays")
st.caption("Prognozowanie opóźnień pociągów w Polsce · Apache Spark / MLlib / Kafka")


def format_number(value: float, decimals: int = 2, unit: str = "") -> str:
    if pd.isna(value):
        return "—"
    return f"{value:.{decimals}f}".replace(".", ",") + unit


@st.cache_data(show_spinner="Wczytywanie danych historycznych…")
def load_stops(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=ANALYSIS_COLUMNS, engine="pyarrow")
    df["service_date"] = pd.to_datetime(df["service_date"], errors="coerce")
    df["scheduled_arrival"] = pd.to_datetime(df["scheduled_arrival"], errors="coerce")
    df["route_id"] = df["route_id"].fillna("Unknown").astype(str)
    df["stop_name"] = df["stop_name"].fillna("Unknown").astype(str)
    return df


def historic_tab() -> None:
    st.subheader("Analiza historycznych opóźnień")
    st.caption("Statystyki postojów i opóźnień na podstawie danych archiwalnych")

    if not CLEAN_STOPS.is_dir():
        st.warning("Brak danych historycznych.")
        return
    try:
        df = load_stops(str(CLEAN_STOPS))
    except Exception as exc:
        st.error(f"Nie udało się wczytać danych historycznych: {exc}")
        return
    if df.empty or df["service_date"].dropna().empty:
        st.info("Brak danych historycznych do wyświetlenia.")
        return

    dates = df["service_date"].dropna().dt.date
    earliest, latest = dates.min(), dates.max()
    with st.expander("🔎 Filtry", expanded=False):
        date_col, route_col = st.columns(2)
        with date_col:
            selected_dates = st.date_input(
                "Zakres dat przejazdów", value=(earliest, latest),
                min_value=earliest, max_value=latest,
            )
        with route_col:
            selected_routes = st.multiselect(
                "Identyfikatory połączeń", sorted(df["route_id"].unique().tolist()),
                placeholder="Wybierz identyfikatory",
            )
        include_special = st.checkbox(
            "Uwzględnij odwołane przejazdy i pominięte postoje", value=True,
        )

    if len(selected_dates) == 2:
        start, end = selected_dates
        df = df.loc[df["service_date"].dt.date.between(start, end)]
    if selected_routes:
        df = df.loc[df["route_id"].isin(selected_routes)]
    if not include_special:
        df = df.loc[(df["trip_status"] == "scheduled") & (df["stop_status"] != "skipped")]
    if df.empty:
        st.info("Brak danych spełniających wybrane filtry.")
        return

    valid = pd.to_numeric(df["arrival_delay_min"], errors="coerce").dropna()
    a, b, c, d = st.columns(4)
    a.metric("Liczba postojów", f"{len(df):,}".replace(",", " "))
    b.metric("Średnie opóźnienie przyjazdu", format_number(valid.mean(), unit=" min"))
    c.metric("Mediana opóźnienia przyjazdu", format_number(valid.median(), unit=" min"))
    d.metric("Odsetek przyjazdów z opóźnieniem powyżej 5 min",
             format_number((valid > 5).mean() * 100, 1, "%") if not valid.empty else "—")

    left, right = st.columns(2)
    with left:
        st.markdown("**Rozkład opóźnień przyjazdu**")
        plot_range = (-20, 60)
        in_range = valid[(valid >= plot_range[0]) & (valid <= plot_range[1])]
        counts, edges = np.histogram(in_range.to_numpy(), bins=40, range=plot_range)
        hist_df = pd.DataFrame({
            "Opóźnienie przyjazdu (min)": (edges[:-1] + edges[1:]) / 2,
            "Liczba postojów": counts,
        })
        fig = px.bar(hist_df, x="Opóźnienie przyjazdu (min)", y="Liczba postojów")
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
        excluded = len(valid) - len(in_range)
        st.caption(
            f"Pokazano opóźnienia od −20 do +60 min. "
            f"Poza zakresem: {excluded:,} postojów (nie pokazano ich na tym wykresie).".replace(",", " ")
        )

    with right:
        st.markdown("**Średnie dzienne opóźnienie przyjazdu**")
        daily = (df.groupby(df["service_date"].dt.date)["arrival_delay_min"]
                 .mean().reset_index(name="Średnie opóźnienie (min)"))
        daily.columns = ["Data", "Średnie opóźnienie (min)"]
        daily["Data"] = daily["Data"].astype(str)
        fig = px.line(daily, x="Data", y="Średnie opóźnienie (min)", markers=True)
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        st.markdown("**Średnie opóźnienie według identyfikatora połączenia**")
        routes = (df.groupby("route_id", as_index=False)
                  .agg(stops=("arrival_delay_min", "size"), mean_delay=("arrival_delay_min", "mean"))
                  .sort_values("stops", ascending=False).head(15))
        fig = px.bar(
            routes, x="route_id", y="mean_delay", hover_data=["stops"],
            labels={"route_id": "Identyfikator połączenia", "mean_delay": "Średnie opóźnienie (min)",
                    "stops": "Liczba postojów"},
        )
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

    with right:
        st.markdown("**Średnie opóźnienie według planowanej godziny przyjazdu**")
        by_hour = (df.dropna(subset=["scheduled_arrival"])
                   .assign(hour=lambda x: x["scheduled_arrival"].dt.hour)
                   .groupby("hour", as_index=False)["arrival_delay_min"].mean())
        fig = px.bar(
            by_hour, x="hour", y="arrival_delay_min",
            labels={"hour": "Planowana godzina przyjazdu", "arrival_delay_min": "Średnie opóźnienie (min)"},
        )
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Liczba postojów według statusu przejazdu**")
    status_counts = (df["trip_status"].fillna("Nieznane").replace({
        "scheduled": "Planowy", "cancelled": "Odwołany", "replacement": "Zastępczy",
    }).value_counts().rename_axis("Status").reset_index(name="Liczba postojów"))
    st.dataframe(status_counts, width="stretch", hide_index=True)
    st.caption("Jeden pociąg może być uwzględniony wielokrotnie, osobno dla każdego postoju.")


def load_recent_predictions() -> pd.DataFrame:
    """Fetch the current predictions from FastAPI (proposed response contract)."""
    request = Request(f"{FASTAPI_URL}/predictions", headers={"Accept": "application/json"})
    with urlopen(request, timeout=5) as response:
        payload = json.load(response)
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError("Expected a JSON array of prediction objects from FastAPI.")
    return pd.DataFrame(payload)


def live_tab() -> None:
    title_col, refresh_col = st.columns([5, 1], vertical_alignment="center")
    with title_col:
        st.subheader("Prognozy opóźnień na żywo")
        st.caption("Monitorowanie przewidywanych opóźnień na kolejnych stacjach")
    with refresh_col:
        if st.button("↻ Odśwież", help="Wczytaj najnowsze dostępne prognozy"):
            st.rerun()

    backend_available = True
    try:
        df = load_recent_predictions()
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, UnicodeError) as exc:
        # Keep the dashboard usable before FastAPI is running.
        backend_available = False
        df = pd.DataFrame()
        st.warning("Brak połączenia z serwerem prognoz.")
        with st.expander("Szczegóły połączenia"):
            st.code(f"GET {FASTAPI_URL}/predictions\n{exc}")

    if not df.empty:
        # Keep the latest available prediction for each trip and next station.
        keys = [x for x in ("trip_id", "next_station") if x in df.columns]
        if keys:
            df = df.drop_duplicates(subset=keys, keep="last")
        if "predicted_delay_min" in df.columns:
            df["predicted_delay_min"] = pd.to_numeric(df["predicted_delay_min"], errors="coerce")

    total = len(df) if not df.empty else 0
    delay_mean = df["predicted_delay_min"].mean() if "predicted_delay_min" in df.columns else float("nan")
    if "predicted_at" in df.columns:
        timestamp = pd.to_datetime(df["predicted_at"], errors="coerce", utc=True).max()
        last_update = timestamp.strftime("%d.%m.%Y %H:%M UTC") if pd.notna(timestamp) else "—"
    else:
        last_update = "—"
    a, b, c = st.columns(3)
    a.metric("Aktualne prognozy", f"{total:,}".replace(",", " ") if total else "—")
    b.metric("Średnie prognozowane opóźnienie", format_number(delay_mean, unit=" min"))
    c.metric("Ostatnia aktualizacja", last_update)

    st.markdown("**Aktualne prognozy**")
    station_col, train_col = st.columns(2)
    with station_col:
        stations = sorted(df["next_station"].dropna().astype(str).unique().tolist()) if "next_station" in df else []
        selected_stations = st.multiselect("Następna stacja", stations, placeholder="Wszystkie stacje")
    with train_col:
        searched_train = st.text_input("Numer lub identyfikator pociągu", placeholder="Wyszukaj pociąg…")

    if df.empty:
        if backend_available:
            st.info("Brak aktywnych prognoz. Wyniki pojawią się po uruchomieniu systemu.")
        return
    if selected_stations and "next_station" in df:
        df = df[df["next_station"].astype(str).isin(selected_stations)]
    if searched_train and "trip_id" in df:
        df = df[df["trip_id"].astype(str).str.contains(searched_train, case=False, regex=False, na=False)]
    if df.empty:
        st.info("Nie znaleziono prognoz spełniających wybrane filtry.")
        return

    names = {
        "trip_id": "Pociąg / kurs", "next_station": "Następna stacja",
        "predicted_delay_min": "Prognozowane opóźnienie (min)",
        "predicted_at": "Czas prognozy", "current_station": "Obecna stacja",
    }
    columns = [c for c in names if c in df.columns]
    st.dataframe(df[columns].rename(columns=names), hide_index=True, width="stretch")


def read_metrics() -> dict | None:
    if not MODEL_METRICS.is_file():
        return None
    value = json.loads(MODEL_METRICS.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Plik metryk powinien zawierać obiekt JSON.")
    return value


def model_tab() -> None:
    st.subheader("Wyniki modeli predykcyjnych")
    st.caption("Ocena skuteczności przewidywania opóźnień pociągów")
    try:
        data = read_metrics()
    except (OSError, ValueError, UnicodeError) as exc:
        st.error(f"Nie udało się wczytać wyników modelu: {exc}")
        data = None

    st.markdown("**Wybrany model**")
    st.write(str(data.get("model") or "Nie wybrano jeszcze modelu") if data else "Nie wybrano jeszcze modelu")
    a, b, c = st.columns(3)
    a.metric("MAE — średni błąd bezwzględny", format_number(data.get("mae"), unit=" min") if data else "—")
    b.metric("RMSE — pierwiastek błędu średniokwadratowego",
             format_number(data.get("rmse"), unit=" min") if data else "—")
    c.metric("R² — współczynnik determinacji", format_number(data.get("r2"), decimals=3) if data else "—")

    st.markdown("**Porównanie modeli**")
    comparison = data.get("models", []) if data else []
    if isinstance(comparison, list) and comparison:
        comparison_df = pd.DataFrame(comparison)
        cols = [key for key in ["model", "mae", "rmse", "r2"] if key in comparison_df.columns]
        st.dataframe(comparison_df[cols].rename(columns={
            "model": "Model", "mae": "MAE (min)", "rmse": "RMSE (min)", "r2": "R²",
        }), width="stretch", hide_index=True)
    else:
        st.dataframe(pd.DataFrame({
            "Model": ["Model bazowy", "Regresja liniowa", "Random Forest", "Gradient Boosted Trees"],
            "MAE (min)": ["—"] * 4, "RMSE (min)": ["—"] * 4,
        }), width="stretch", hide_index=True)
        st.caption("Zestawienie zostanie uzupełnione po ocenie modeli; obecnie brak wyników.")

    st.markdown("**Prognozy a wartości referencyjne**")
    if TEST_PREDICTIONS.exists():
        try:
            test_df = pd.read_parquet(TEST_PREDICTIONS, columns=["label", "prediction"])
            test_df = test_df.dropna(subset=["label", "prediction"])
            if not test_df.empty:
                points = test_df.sample(n=min(len(test_df), 3000), random_state=42)
                fig = px.scatter(points, x="label", y="prediction", opacity=0.35,
                                 labels={"label": "Opóźnienie referencyjne (min)",
                                         "prediction": "Opóźnienie prognozowane (min)"})
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("Brak przykładów testowych do porównania.")
        except (OSError, ValueError, KeyError, ImportError) as exc:
            st.warning(f"Nie udało się wyświetlić wykresu porównawczego: {exc}")
    else:
        st.info("Wykres porównawczy pojawi się po zapisaniu predykcji dla zbioru testowego.")

    st.markdown("**O modelu**")
    if data and isinstance(data.get("datasets"), dict):
        split = data["datasets"]
        st.dataframe(pd.DataFrame([
            {"Zbiór": title, "Zakres / liczba przykładów": str(split.get(key, "—"))}
            for key, title in [("train", "Treningowy"), ("validation", "Walidacyjny"), ("test", "Testowy")]
        ]), width="stretch", hide_index=True)
    else:
        st.caption("Zakresy zbiorów treningowego, walidacyjnego i testowego zostaną podane po integracji wyników.")


tab_live, tab_history, tab_model = st.tabs(["🔴 Na żywo", "📊 Analiza historyczna", "🧠 Model"])
with tab_live:
    live_tab()
with tab_history:
    historic_tab()
with tab_model:
    model_tab()
