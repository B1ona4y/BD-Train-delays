"""Streamlit dashboard.

Run from the repository root:
    python -m streamlit run dashboard/app.py

The model (see docs/classifiers.md) answers: a train leaves its current stop.
What is the chance that its delay grows by at least 3 (or 5) minutes by the 3rd stop from here?
The forecast in minutes stays the current delay: the regression could not beat it (docs/horizons.md).

Data sources:
    data/clean/clean_stops.parquet/                       - historical analysis
    data/horizons/k3/classifier_test_upgrade/             - final check on the test days
        test_metrics.json, grow_<X>min/test_predictions.parquet
        (created by src/models/classification/train_classifiers.py --final; the older classifier_test/ is used if missing)
    data/horizons/k<k>/classifier/classifier_metrics.json - all horizons on the validation day
    data/horizons/k3/classifier/feature_importance_gbt.json - src/models/classification/feature_importance.py
    FastAPI GET /predictions                              - live predictions (PROPOSED API contract)

Proposed contract of GET /predictions: a JSON array, one object per train, for example
    {"trip_id": "PLK_KW_2026_318561252", "route_id": "KW_RE1",
     "current_station": "Kraków Główny", "target_station": "Kraków Płaszów",
     "stops_ahead": 3, "current_delay_min": 4.5,
     "p_grow_3min": 0.27, "p_grow_5min": 0.15,
     "predicted_at": "2026-12-02T10:15:00Z"}
p_grow_3min / p_grow_5min: chance (0-1) that the delay grows by >= 3 / >= 5 min by target_station.
Missing fields are allowed: the table shows only the columns that come.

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
# Proposed integration contract (not finalized): FastAPI returns a JSON array from GET /predictions.
# Set FASTAPI_URL to the backend address (e.g. http://fastapi:8000 in Docker).
FASTAPI_URL = os.getenv("FASTAPI_URL", "http://localhost:8000").rstrip("/")

# The chosen model: GBT, 3 stops ahead (docs/classifiers.md).
HORIZON = 3
HORIZONS_DIR = ROOT / "data" / "horizons"
VALIDATION_DIR = HORIZONS_DIR / f"k{HORIZON}" / "classifier"
TEST_DIRS = [HORIZONS_DIR / f"k{HORIZON}" / "classifier_test_upgrade",
             HORIZONS_DIR / f"k{HORIZON}" / "classifier_test"]
FEATURE_IMPORTANCE = VALIDATION_DIR / "feature_importance_gbt.json"
MODEL = "gbt"
RULE = "edge_share_gain_3min"
GROWTH_MINUTES = (3, 5)
# Alarm threshold: the chance at which the model catches 30% of the growth events on the validation day
# (docs/classifiers.md, "Second check on the test days"). It is computed from the validation predictions;
# these rounded values are used only when that file is missing.
ALARM_RECALL = 0.3
ALARM_THRESHOLD_FALLBACK = {3: 0.205, 5: 0.130}
# About 6% of trains lose 3+ minutes by the 3rd stop: a higher chance is above average.
AVERAGE_RATE_3MIN = 0.06

ANALYSIS_COLUMNS = [
    "service_date", "route_id", "stop_name", "scheduled_arrival",
    "arrival_delay_min", "departure_delay_min", "trip_status",
    "stop_status", "delay_source",
]
GROUP_NAMES = {
    "segment history (N -> N+k)": "Historia odcinka (wcześniejsze dni)",
    "single hops history": "Historia pojedynczych odcinków trasy",
    "current delay": "Obecne opóźnienie",
    "trip history": "Historia tego pociągu (ostatnie stacje)",
    "other trains, last hour": "Inne pociągi w ostatniej godzinie",
    "recent losses on the way": "Ostatnie straty innych pociągów na trasie",
    "train ahead": "Pociąg jadący przed nami",
    "timetable": "Rozkład jazdy",
    "timetable pace": "Zapas czasu w rozkładzie",
    "route": "Linia i przewoźnik",
    "place in the trip": "Miejsce w trasie",
    "network load": "Obciążenie stacji",
    "weather": "Pogoda",
}

st.set_page_config(page_title="TrainDelays", page_icon="🚆", layout="wide", initial_sidebar_state="collapsed")
st.title("🚆 TrainDelays")
st.caption("Prognozowanie opóźnień pociągów w Polsce · Apache Spark / MLlib / Kafka")


def format_number(value: float, decimals: int = 2, unit: str = "") -> str:
    if pd.isna(value):
        return "—"
    return f"{value:.{decimals}f}".replace(".", ",") + unit


def format_percent(value: float, decimals: int = 1) -> str:
    return format_number(value * 100, decimals, "%") if pd.notna(value) else "—"


def format_count(value: int) -> str:
    return f"{value:,}".replace(",", " ")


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
    """Fetch the current predictions from FastAPI (proposed response contract, see the top of the file)."""
    request = Request(f"{FASTAPI_URL}/predictions", headers={"Accept": "application/json"})
    with urlopen(request, timeout=5) as response:
        payload = json.load(response)
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError("Expected a JSON array of prediction objects from FastAPI.")
    return pd.DataFrame(payload)


@st.cache_data(show_spinner=False)
def alarm_threshold(minutes: int) -> float:
    """The chance at which the model catches ALARM_RECALL of the growth events on the validation day."""
    path = VALIDATION_DIR / f"grow_{minutes}min" / "validation_predictions.parquet"
    try:
        df = pd.read_parquet(path, columns=["event", f"p_{MODEL}"], engine="pyarrow").dropna()
    except (OSError, ValueError, KeyError, ImportError):
        return ALARM_THRESHOLD_FALLBACK[minutes]
    if df.empty or df["event"].sum() == 0:
        return ALARM_THRESHOLD_FALLBACK[minutes]
    df = df.sort_values(f"p_{MODEL}", ascending=False, kind="mergesort")
    caught = (df["event"].cumsum() / df["event"].sum()).to_numpy()
    return float(df[f"p_{MODEL}"].to_numpy()[np.argmax(caught >= ALARM_RECALL)])


def risk_level(chance: float, high: float) -> str:
    """Risk of growth >= 3 min: high from the alarm threshold, raised above the average rate."""
    if pd.isna(chance):
        return "—"
    if chance >= high:
        return "🔴 Wysokie"
    if chance >= AVERAGE_RATE_3MIN:
        return "🟡 Podwyższone"
    return "🟢 Niskie"


def prepare_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the latest prediction of every train, add the risk level, riskiest trains first."""
    df = df.copy()
    for column in ("p_grow_3min", "p_grow_5min", "current_delay_min", "stops_ahead"):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    if "predicted_at" in df.columns:
        df["predicted_at"] = pd.to_datetime(df["predicted_at"], errors="coerce", utc=True)
        df = df.sort_values("predicted_at", kind="mergesort", na_position="first")
    if "trip_id" in df.columns:
        df = df.drop_duplicates(subset="trip_id", keep="last")
    if "p_grow_3min" in df.columns:
        high = alarm_threshold(3)
        df["risk"] = df["p_grow_3min"].map(lambda p: risk_level(p, high))
        df = df.sort_values("p_grow_3min", ascending=False, kind="mergesort", na_position="last")
    return df.reset_index(drop=True)


def live_tab() -> None:
    title_col, refresh_col = st.columns([5, 1], vertical_alignment="center")
    with title_col:
        st.subheader("Ryzyko wzrostu opóźnień na żywo")
        st.caption(f"Szansa, że opóźnienie pociągu wzrośnie o co najmniej 3 (lub 5) minut "
                   f"do {HORIZON}. stacji od obecnej")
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
        df = prepare_predictions(df)

    threshold = alarm_threshold(3)
    total = len(df)
    high = int((df["p_grow_3min"] >= threshold).sum()) if "p_grow_3min" in df.columns else None
    if "predicted_at" in df.columns and df["predicted_at"].notna().any():
        last_update = df["predicted_at"].max().strftime("%d.%m.%Y %H:%M UTC")
    else:
        last_update = "—"
    a, b, c = st.columns(3)
    a.metric("Aktualne prognozy", format_count(total) if total else "—")
    b.metric(f"Wysokie ryzyko (szansa ≥ {format_percent(threshold)})",
             format_count(high) if high is not None and total else "—")
    c.metric("Ostatnia aktualizacja", last_update)

    st.markdown("**Aktualne prognozy**")
    station_col, train_col, high_col = st.columns([2, 2, 1], vertical_alignment="bottom")
    with station_col:
        saved_stations = st.session_state.get("live_selected_stations", [])
        current_stations = (
            df["current_station"].dropna().astype(str).unique().tolist()
            if "current_station" in df.columns else []
        )
        stations = sorted(set(current_stations) | set(saved_stations))
        selected_stations = st.multiselect(
            "Obecna stacja",
            stations,
            key="live_selected_stations",
            placeholder="Wszystkie stacje",
        )
    with train_col:
        searched_train = st.text_input(
            "Numer lub identyfikator pociągu",
            key="live_searched_train",
            placeholder="Wyszukaj pociąg…",
        )
    with high_col:
        only_high = st.checkbox("Tylko wysokie ryzyko", key="live_only_high")
    if df.empty:
        if backend_available:
            st.info("Brak aktywnych prognoz. Wyniki pojawią się po uruchomieniu systemu.")
        return
    if selected_stations and "current_station" in df.columns:
        df = df[df["current_station"].astype(str).isin(selected_stations)]
    if searched_train:
        found = pd.Series(False, index=df.index)
        for column in ("trip_id", "route_id"):
            if column in df.columns:
                found |= df[column].astype(str).str.contains(searched_train, case=False, regex=False, na=False)
        df = df[found]
    if only_high and "p_grow_3min" in df.columns:
        df = df[df["p_grow_3min"] >= threshold]
    if df.empty:
        st.info("Nie znaleziono prognoz spełniających wybrane filtry.")
        return

    names = {
        "risk": "Ryzyko",
        "trip_id": "Pociąg / kurs",
        "route_id": "Linia",
        "current_station": "Obecna stacja",
        "target_station": f"Stacja prognozy (+{HORIZON})",
        "current_delay_min": "Obecne opóźnienie (min)",
        "p_grow_3min": "Szansa wzrostu o ≥ 3 min",
        "p_grow_5min": "Szansa wzrostu o ≥ 5 min",
        "predicted_at": "Czas prognozy",
    }
    shown = df[[c for c in names if c in df.columns]].copy()
    for column in ("p_grow_3min", "p_grow_5min"):
        if column in shown.columns:
            shown[column] = shown[column] * 100
    config = {}
    for column in ("p_grow_3min", "p_grow_5min"):
        if column in shown.columns:
            config[names[column]] = st.column_config.ProgressColumn(
                names[column], min_value=0, max_value=100, format="%.0f%%")
    if "current_delay_min" in shown.columns:
        config[names["current_delay_min"]] = st.column_config.NumberColumn(format="%.1f")
    st.dataframe(shown.rename(columns=names), hide_index=True, width="stretch", column_config=config)
    st.caption(
        f"Wysokie ryzyko: szansa wzrostu o ≥ 3 min co najmniej {format_percent(threshold)}. "
        f"Przy tym progu na dniach testowych 36% alarmów było trafnych (wybór losowy: 6%). "
        f"Podwyższone: powyżej średniej ({format_percent(AVERAGE_RATE_3MIN, 0)} pociągów). "
        f"Prognoza w minutach to obecne opóźnienie."
    )


# ---------- Model tab ----------

def read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} powinien zawierać obiekt JSON.")
    return value


def find_test_dir() -> Path | None:
    return next((d for d in TEST_DIRS if (d / "test_metrics.json").is_file()), None)


@st.cache_data(show_spinner="Wczytywanie prognoz z dni testowych…")
def load_test_predictions(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["service_date", "event", f"p_{MODEL}", RULE], engine="pyarrow")
    return df.dropna(subset=["event", f"p_{MODEL}", RULE])


def precision_recall(y: np.ndarray, score: np.ndarray, points: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Recall and precision at every distinct score, from the highest down (equal scores together)."""
    order = np.argsort(-score, kind="mergesort")
    y, score = y[order], score[order]
    last_of_each = np.r_[np.flatnonzero(np.diff(score)), len(y) - 1]
    tp = np.cumsum(y)[last_of_each]
    recall = tp / y.sum()
    precision = tp / (last_of_each + 1)
    keep = np.unique(np.linspace(0, len(recall) - 1, points).astype(int))
    return recall[keep], precision[keep]


def alarm_summary(df: pd.DataFrame, threshold: float) -> dict:
    """Alarms of the model at the threshold, and of the rule with the same number of alarms."""
    alarms = df[f"p_{MODEL}"] >= threshold
    count = int(alarms.sum())
    events = int(df["event"].sum())
    found_model = int(df.loc[alarms, "event"].sum())
    top_rule = df.sort_values(RULE, ascending=False, kind="mergesort").head(count)
    found_rule = int(top_rule["event"].sum())
    return {"alarms": count, "events": events, "found_model": found_model, "found_rule": found_rule}


def horizon_rows(minutes: int) -> list[dict]:
    """The best model of every horizon on the validation day (PR-AUC)."""
    rows = []
    for path in sorted(HORIZONS_DIR.glob("k*/classifier/classifier_metrics.json"),
                       key=lambda p: int(p.parent.parent.name[1:]) if p.parent.parent.name[1:].isdigit() else 0):
        k = path.parent.parent.name[1:]
        if not k.isdigit():
            continue
        block = json.loads(path.read_text(encoding="utf-8"))["thresholds"].get(f"grow_{minutes}min")
        if not block or not block.get("models"):
            continue
        best = max(block["models"], key=lambda m: block["models"][m]["pr_auc"])
        model, rule = block["models"][best], block["rules"][block["best_rule"]]
        rows.append({
            "k (stacji do przodu)": int(k),
            "Wybrany": "✓" if int(k) == HORIZON else "",
            "Częstość wzrostu": format_percent(rule["event_rate"]),
            "Najlepszy model": {"gbt": "GBT", "random_forest": "Random Forest",
                                "logistic_regression": "Regresja logistyczna"}.get(best, best),
            "PR-AUC modelu": format_number(model["pr_auc"], 3),
            "PR-AUC reguły": format_number(rule["pr_auc"], 3),
            "Model vs reguła": f"{(model['pr_auc'] / rule['pr_auc'] - 1) * 100:+.0f}%",
            "× losowo": format_number(model["pr_auc_lift"], 1),
            "ROC-AUC": format_number(model["roc_auc"], 3),
        })
    return rows


def model_tab() -> None:
    st.subheader("Model: ryzyko wzrostu opóźnienia")
    st.caption("Wyniki na dniach testowych, których model nie widział podczas uczenia")

    try:
        test_dir = find_test_dir()
        test = read_json(test_dir / "test_metrics.json") if test_dir else None
    except (OSError, ValueError, UnicodeError) as exc:
        st.error(f"Nie udało się wczytać wyników modelu: {exc}")
        return
    if not test:
        st.info("Wyniki pojawią się po końcowym sprawdzeniu modelu na dniach testowych "
                "(src/models/classification/train_classifiers.py --final, zob. README).")
        return

    train_days, test_days = test.get("training_days", ["—", "—"]), test.get("evaluated_days", ["—", "—"])
    params = test.get("model_parameters", {}).get(MODEL, {})
    st.markdown(
        f"**Wybrany model:** Gradient Boosted Trees (Spark MLlib), {params.get('max_iter', '—')} drzew "
        f"o głębokości {params.get('max_depth', '—')}.  \n"
        f"**Pytanie:** pociąg odjeżdża ze stacji. Jaka jest szansa, że jego opóźnienie wzrośnie "
        f"o co najmniej 3 (lub 5) minut do {HORIZON}. stacji od obecnej?  \n"
        f"**Uczenie:** {train_days[0]} – {train_days[1]} ({format_count(test.get('fit_rows', 0))} odjazdów). "
        f"**Test:** {test_days[0]} – {test_days[1]} ({format_count(test.get('validation_rows', 0))} odjazdów)."
    )
    st.caption("Dlaczego nie minuty: regresja nie pokonała prognozy „opóźnienie się nie zmieni” na żadnym "
               "horyzoncie (docs/horizons.md). Prognoza w minutach to obecne opóźnienie, a model ocenia ryzyko "
               "jego wzrostu. Reguła do porównania: udział pociągów, które na tym odcinku traciły 3+ min "
               "we wcześniejszych dniach.")

    minutes = st.radio("Wzrost opóźnienia o co najmniej", GROWTH_MINUTES, horizontal=True,
                       format_func=lambda m: f"{m} min")
    name = f"grow_{minutes}min"
    block = test["thresholds"].get(name)
    if not block or MODEL not in block.get("models", {}):
        st.info(f"Brak wyników dla wzrostu o ≥ {minutes} min.")
        return
    model, rule = block["models"][MODEL], block["rules"][block["best_rule"]]
    recall_key = next((k for k in model if k.startswith("precision_at_recall_")), None)

    a, b, c, d = st.columns(4)
    a.metric("PR-AUC modelu (główna miara)", format_number(model["pr_auc"], 3),
             delta=f"{(model['pr_auc'] / rule['pr_auc'] - 1) * 100:+.0f}% vs reguła")
    b.metric("PR-AUC reguły / losowo", f"{format_number(rule['pr_auc'], 3)} / "
             f"{format_number(model['event_rate'], 3)}")
    c.metric("ROC-AUC modelu (0,5 = rzut monetą)", format_number(model["roc_auc"], 3),
             delta=f"{model['roc_auc'] - rule['roc_auc']:+.3f} vs reguła".replace(".", ","))
    d.metric("Trafne alarmy przy 30% wykrytych", format_percent(model[recall_key]) if recall_key else "—",
             delta=(f"{(model[recall_key] - rule[recall_key]) * 100:+.1f} pp vs reguła".replace(".", ",")
                    if recall_key else None))
    st.caption(f"Wzrost o ≥ {minutes} min zdarzył się w {format_percent(model['event_rate'])} odjazdów "
               f"({format_count(model['events'])} z {format_count(model['rows'])}). PR-AUC losowego wyboru "
               f"równa się tej częstości. Brier: {format_number(model['calibration']['brier'], 4)}.")

    predictions = None
    path = test_dir / name / "test_predictions.parquet"
    if path.exists():
        try:
            predictions = load_test_predictions(str(path))
        except (OSError, ValueError, KeyError, ImportError) as exc:
            st.warning(f"Nie udało się wczytać prognoz testowych: {exc}")

    st.markdown("**Ile wzrostów wykrywa model przy progu alarmu**")
    if predictions is not None and not predictions.empty:
        threshold = alarm_threshold(minutes)
        s = alarm_summary(predictions, threshold)
        a, b, c = st.columns(3)
        a.metric(f"Alarmy (szansa ≥ {format_percent(threshold)})", format_count(s["alarms"]))
        a.caption("Próg wybrany na dniu walidacyjnym, przed testem.")
        b.metric("Wykryte wzrosty: model", format_count(s["found_model"]),
                 delta=(f"{(s['found_model'] / s['found_rule'] - 1) * 100:+.0f}% vs reguła"
                        if s["found_rule"] else None))
        b.caption(f"Reguła przy tej samej liczbie alarmów: {format_count(s['found_rule'])}. "
                  f"Wszystkich wzrostów: {format_count(s['events'])}.")
        right = s["found_model"] / s["alarms"] if s["alarms"] else float("nan")
        c.metric("Trafne alarmy: model / reguła / losowo",
                 f"{format_percent(right)} / "
                 f"{format_percent(s['found_rule'] / s['alarms'] if s['alarms'] else float('nan'))} / "
                 f"{format_percent(model['event_rate'])}")
        c.caption("Accuracy nie jest pokazywana: odpowiedź „nigdy nie wzrośnie” ma ją wyższą niż 94%, "
                  "choć nie wykrywa żadnego wzrostu.")
    else:
        st.info("Brak prognoz z dni testowych (test_predictions.parquet).")

    left, right = st.columns(2)
    with left:
        st.markdown("**Krzywa precyzja–czułość: model a reguła**")
        if predictions is not None and not predictions.empty:
            y = predictions["event"].to_numpy(dtype=np.int64)
            curves = []
            for label, column in (("Model GBT", f"p_{MODEL}"), ("Reguła", RULE)):
                recall, precision = precision_recall(y, predictions[column].to_numpy(dtype=np.float64))
                curves.append(pd.DataFrame({"Czułość (wykryte wzrosty)": recall,
                                            "Precyzja (trafne alarmy)": precision, "Metoda": label}))
            fig = px.line(pd.concat(curves), x="Czułość (wykryte wzrosty)", y="Precyzja (trafne alarmy)",
                          color="Metoda")
            fig.add_hline(y=model["event_rate"], line_dash="dot",
                          annotation_text="wybór losowy", annotation_position="top right")
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis_tickformat=".0%", yaxis_tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
            st.caption("Im wyżej krzywa, tym więcej trafnych alarmów przy tej samej liczbie wykrytych wzrostów.")
        else:
            st.info("Wykres pojawi się po zapisaniu prognoz z dni testowych.")

    with right:
        st.markdown("**Czy procenty modelu są wiarygodne (kalibracja)**")
        bins = pd.DataFrame(model["calibration"]["bins"])
        if not bins.empty:
            fig = px.line(bins, x="mean_predicted", y="observed_rate", markers=True,
                          hover_data={"bin": True, "rows": True},
                          labels={"mean_predicted": "Szansa podana przez model",
                                  "observed_rate": "Jak często naprawdę się zdarzyło",
                                  "bin": "Przedział", "rows": "Odjazdy"})
            top = float(max(bins["mean_predicted"].max(), bins["observed_rate"].max()))
            fig.add_shape(type="line", x0=0, y0=0, x1=top, y1=top, line=dict(dash="dot", color="gray"))
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis_tickformat=".0%", yaxis_tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
            st.caption("Linia przerywana: idealna zgodność. Punkt blisko niej oznacza, że np. „25%” "
                       "naprawdę zdarza się w około 25% przypadków.")

    st.markdown("**Wyniki dla każdego dnia testowego (PR-AUC)**")
    per_day = block.get("per_day", {})
    if per_day:
        st.dataframe(pd.DataFrame([
            {"Dzień": day,
             "Częstość wzrostu": format_percent(d["rule"]["event_rate"]),
             "Reguła": format_number(d["rule"]["pr_auc"], 3),
             "Model": format_number(d["models"][MODEL]["pr_auc"], 3),
             "Model vs reguła": f"{(d['models'][MODEL]['pr_auc'] / d['rule']['pr_auc'] - 1) * 100:+.0f}%"}
            for day, d in per_day.items() if MODEL in d.get("models", {})
        ]), width="stretch", hide_index=True)

    left, right = st.columns(2)
    with left:
        st.markdown("**Co model bierze pod uwagę**")
        try:
            importance = read_json(FEATURE_IMPORTANCE)
        except (OSError, ValueError, UnicodeError):
            importance = None
        groups = ((importance or {}).get("thresholds", {}).get(name, {}).get("groups") or {})
        base = (importance or {}).get("thresholds", {}).get(name, {}).get("pr_auc")
        if groups and base:
            drops = pd.DataFrame([{"Grupa cech": GROUP_NAMES.get(g, g), "Spadek PR-AUC": v["pr_auc_drop"] / base}
                                  for g, v in groups.items()]).sort_values("Spadek PR-AUC")
            fig = px.bar(drops, x="Spadek PR-AUC", y="Grupa cech", orientation="h")
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis_tickformat=".0%", yaxis_title=None)
            st.plotly_chart(fig, width="stretch")
            st.caption("O ile spada PR-AUC, gdy wartości grupy cech zostaną losowo przemieszane "
                       "(dzień walidacyjny). Pogoda: w danych prawie nie było śniegu.")
        else:
            st.info("Ważność cech pojawi się po uruchomieniu src/models/classification/feature_importance.py.")

    with right:
        st.markdown("**Ile stacji do przodu: porównanie horyzontów (dzień walidacyjny)**")
        rows = horizon_rows(minutes)
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.caption("PR-AUC rośnie z k, bo wzrost opóźnienia na dłuższym odcinku zdarza się częściej. "
                       "Porównuj „× losowo”, ROC-AUC i przewagę nad regułą: im dalej, tym trudniej.")
        else:
            st.info("Porównanie pojawi się po uruchomieniu scripts/run_classifiers.sh.")


tab_live, tab_history, tab_model = st.tabs(["🔴 Na żywo", "📊 Analiza historyczna", "🧠 Model"])
with tab_live:
    live_tab()
with tab_history:
    historic_tab()
with tab_model:
    model_tab()
