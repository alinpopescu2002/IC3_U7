"""
CP4: test pe AN nevazut (leave-one-year-out) cu date reale 2023 + 2024, PM10.

Date 2023: OpenAQ are in 2023 doar cele 7 statii de referinta EEA (RO0065A-RO0072A); reteaua B-x
(~55 de statii) apare abia in 2024. De aceea testul are doua directii:
  2023 -> 2024  parametrii (GP, RF) invatati DOAR pe 2023 (7 statii), aplicati pe statiile ascunse din 2024
                (5 fold-uri spatiale x 3 seed-uri, ca la CP3). Comparat pereche cu aceleasi modele invatate
                pe 2024 ("in an"), pe exact aceleasi statie-zile.
  2024 -> 2023  parametrii invatati pe 2024, aplicati in 2023 pe fiecare din cele 7 statii, ascunsa pe rand
                (leave-one-station-out), cu celelalte 6 ca vecini. Comparat cu modelele invatate pe 2023.
La inferenta modelul vede, ca in exploatare, doar valorile statiilor vecine din ziua prezisa.

Pregatire (o singura data):
  python src/01_download_openaq.py --start 2023-01-01 --end 2024-01-01
      -> redenumit data/raw/openaq_hourly_2023.csv
  python src/02_landsat_lst_gee.py --project <ID> --start 2023-01-01 --end 2024-01-01
      -> redenumit data/raw/landsat_lst_stations_monthly_2023.csv  (optional; fara el, LST 2023 = media)
Rulare: python src/09_loyo.py
Iesiri: data/processed/pm_daily_2023.csv, cp4_loyo.csv, cp4_loyo_info.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
TARGET = "pm10"
METHODS = ["Medie oraș (zi)", "IDW", "RF (A)", "GP (coord)", "GP (coord+LST)"]
LEARNED = ["RF (A)", "GP (coord)", "GP (coord+LST)"]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D = _load("build", "03_build_dataset.py")
U = _load("unseen", "08_unseen_ablation.py")
B, G = U.B, U.G


def clim_ym(Yv, known, days):
    """Climatologie pe (an, luna): pe doi ani nu amestec luna din 2023 cu cea din 2024."""
    ym = (days.year * 100 + days.month).to_numpy()
    out = np.full(Yv.shape, np.nan)
    for k in np.unique(ym):
        r = ym == k
        v = Yv[r][known[r]]
        out[r] = v.mean() if v.size else np.nan
    return out


B.clim = clim_ym


# ---------------------------------------------------------------- date 2023
def build_2023():
    h = pd.read_csv(RAW / "openaq_hourly_2023.csv")
    h["datetime_utc"] = pd.to_datetime(h["datetime_utc"], utc=True, errors="coerce")
    log = {}
    h = D.clean(h, log)
    d = D.to_daily(h)
    daily = d[d.valid].pivot_table(index=["station_id", "date"], columns="parameter", values="value").reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily[daily.date.dt.year == 2023]
    p = RAW / "landsat_lst_stations_monthly_2023.csv"
    lst_ok = p.exists()
    if lst_ok:
        lst = pd.read_csv(p)
        daily["month"] = daily.date.dt.strftime("%Y-%m")
        daily = daily.merge(lst[["station_id", "month", "lst_c"]], on=["station_id", "month"], how="left")
    else:
        daily["lst_c"] = np.nan
    daily.to_csv(PROC / "pm_daily_2023.csv", index=False)
    return daily, log, lst_ok


def load_two_years(d23):
    d24 = pd.read_csv(PROC / "pm_daily_aligned.csv", parse_dates=["date"])
    st = pd.read_csv(PROC / "stations.csv").drop_duplicates("station_id").set_index("station_id")
    d = pd.concat([d23[["station_id", "date", TARGET, "lst_c"]], d24[["station_id", "date", TARGET, "lst_c"]]])
    d = d.dropna(subset=[TARGET])
    stations = sorted(d24.dropna(subset=[TARGET]).station_id.unique())
    unknown = set(d.station_id) - set(stations)
    d = d[d.station_id.isin(stations)]
    days = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    Y = d.pivot_table(index="date", columns="station_id", values=TARGET).reindex(index=days, columns=stations)
    L = d.pivot_table(index="date", columns="station_id", values="lst_c").reindex(index=days, columns=stations)
    L = L.apply(lambda c: c.fillna(L.mean(axis=1)))
    L = L.fillna(L.stack().mean()).to_numpy()
    s = st.loc[stations]
    xy = np.c_[(s.longitude - 26.1) * 111.32 * np.cos(np.radians(B.LAT0)), (s.latitude - B.LAT0) * 110.57]
    return Y.to_numpy(), Y.notna().to_numpy(), L, xy, days, stations, unknown


# ---------------------------------------------------------------- experimente
def cells_for(Yv, L, xy, days, stations, known, fits, test, seed, extra):
    """Ruleaza metodele o data pe fiecare `fit` (nume -> masca) si pune predictiile in coloane `metoda|fit`."""
    out = None
    for fname, fit in fits.items():
        preds, sds, _ = U.run_methods(Yv, L, xy, days, known, fit, test, seed)
        df = U.to_cells(Yv, stations, days, test, preds, sds, extra)
        df = df.rename(columns={c: f"{c.split(' |')[0]}|{fname}" + (" |cov90" if "|cov90" in c else "")
                                for c in df.columns if c.split(" |")[0] in METHODS})
        out = df if out is None else out.join(df[[c for c in df.columns if "|" in c]])
    return out


def evaluate(Yv, obs, L, xy, days, stations):
    year = days.year.to_numpy()
    y23, y24 = (year == 2023)[:, None], (year == 2024)[:, None]
    st23 = obs[year == 2023].any(0)
    parts = {"2023 → 2024": [], "2024 → 2023": []}
    for seed in U.SEEDS:
        fold = G.folds_for_seed(stations, seed)
        for f in range(U.N_FOLDS):
            te = fold == f
            known = obs & ~te[None, :]
            test = obs & te[None, :] & y24
            if not test.any():
                continue
            parts["2023 → 2024"].append(cells_for(
                Yv, L, xy, days, stations, known, {"an nevăzut": known & y23, "în an": known & y24},
                test, seed, dict(seed=seed, fold=f)))
            print(f"  2023→2024 seed {seed} fold {f}", flush=True)
        for j in np.where(st23)[0]:
            te = np.zeros(len(stations), bool); te[j] = True
            known = obs & ~te[None, :]
            test = obs & te[None, :] & y23
            parts["2024 → 2023"].append(cells_for(
                Yv, L, xy, days, stations, known, {"an nevăzut": known & y24, "în an": known & y23},
                test, seed, dict(seed=seed, fold=int(j))))
        print(f"  2024→2023 seed {seed} (LOSO pe {st23.sum()} statii)", flush=True)

    rows, rng = [], np.random.default_rng(0)
    for case, ps in parts.items():
        c = pd.concat(ps, ignore_index=True)
        c = c.rename(columns={"IDW|an nevăzut": "IDW"})
        cols_unseen = [f"{m}|an nevăzut" if m != "IDW" else "IDW" for m in METHODS]
        tab, n_st, n_cells = U.boot_table(c, cols_unseen, "IDW", rng)
        for m, col in zip(METHODS, cols_unseen):
            r = tab[tab.method == col].iloc[0]
            row = dict(case=case, method=m, n_test_stations=n_st, n_station_days=n_cells,
                       mean_y=c[c.seed == c.seed.iloc[0]].y.mean(),
                       rmse=r.rmse, rmse_lo=r.rmse_lo, rmse_hi=r.rmse_hi,
                       d_vs_idw=r.delta, d_vs_idw_lo=r.delta_lo, d_vs_idw_hi=r.delta_hi,
                       coverage90=c[f"{m}|an nevăzut |cov90"].mean() if f"{m}|an nevăzut |cov90" in c else np.nan)
            if m in LEARNED:   # costul anului nevazut: acelasi model, invatat pe alt an vs. pe anul testat
                t2, _, _ = U.boot_table(c, [f"{m}|an nevăzut", f"{m}|în an"], f"{m}|în an", rng)
                r2 = t2.iloc[0]
                row.update(rmse_in_year=t2.iloc[1].rmse, cost_unseen_year=r2.delta,
                           cost_lo=r2.delta_lo, cost_hi=r2.delta_hi)
            rows.append(row)
    out = pd.DataFrame(rows)
    out["nrmse_pct"] = 100 * out.rmse / out.mean_y
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d23, log, lst_ok = build_2023()
    Yv, obs, L, xy, days, stations, unknown = load_two_years(d23)
    year = days.year.to_numpy()
    info = dict(target=TARGET, lst_2023=lst_ok,
                stations_2023=int(obs[year == 2023].any(0).sum()), stations_2024=int(obs[year == 2024].any(0).sum()),
                station_days_2023=int(obs[year == 2023].sum()), station_days_2024=int(obs[year == 2024].sum()),
                stations_2023_not_in_2024=sorted(int(s) for s in unknown), cleaning_2023=log)
    print(json.dumps({k: v for k, v in info.items() if k != "cleaning_2023"}, ensure_ascii=False))
    res = evaluate(Yv, obs, L, xy, days, stations)
    num = res.select_dtypes("number").columns.drop(["n_test_stations", "n_station_days"])
    res[num] = res[num].round(3)
    res.to_csv(PROC / "cp4_loyo.csv", index=False)
    (PROC / "cp4_loyo_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
