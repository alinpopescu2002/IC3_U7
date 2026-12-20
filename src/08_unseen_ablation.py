"""
CP4: predictie pe cazuri nevazute + ablatie pe surse.
Sarcina ramane cea din CP2/CP3: PM zilnic intr-o statie "ascunsa", din celelalte statii din aceeasi zi.

Distinctia importanta (noua fata de CP3):
  known    = observatiile disponibile la inferenta (statiile de antrenare, in ziua respectiva) -> intrari
  fit_mask = observatiile din care se INVATA parametrii (hiperparametri GP, arbori RF), fit_mask ⊆ known
La CP3 fit_mask = known. Aici, pentru "perioada" si "eveniment", fit_mask exclude zilele de test,
deci modelul nu a vazut niciodata acel regim; vede doar valorile statiilor vecine din ziua respectiva,
exact ca in exploatare.

1) Cazuri nevazute (PM10; statiile de test sunt mereu ascunse complet):
   referinta  - 5 fold-uri spatiale x 3 seed-uri, toate zilele (ca la CP3)
   zona       - periferia (> 8 km de centru) ascunsa integral; antrenare doar pe statiile din centru
   perioada   - oct-dec 2024 nevazut la antrenare (parametri invatati pe ian-aug)
                (testul pe an real, 2023 <-> 2024, e in 09_loyo.py)
   eveniment  - zilele cu media orasului >= 50 ug/m3 PM10 (valoarea limita UE pe 24 h), nevazute la antrenare
2) Ablatie pe surse (pm10 si pm25, 5 fold-uri spatiale x 3 seed-uri): scot cate o sursa si masor
   Delta RMSE fata de modelul complet, pereche pe aceleasi statie-zile, IC 95% bootstrap pe statii.

Rulare: python src/08_unseen_ablation.py      (~5 min)
Iesiri: data/processed/cp4_unseen.csv, cp4_ablation.csv, cp4_info.json, figures/fig_cp4_unseen.png
"""
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
PROC, FIG, RAW = ROOT / "data" / "processed", ROOT / "figures", ROOT / "data" / "raw"
AE_PCS = 3                         # componente principale AlphaEarth folosite in kernelul GP
SEEDS = [42, 7, 123]
N_FOLDS = 5
N_BOOT = 2000
Z90 = 1.6449
CENTER = (44.4323, 26.1063)        # lat, lon (ca la 01_download_openaq.py)
R_PERIF_KM = 8.0
EVENT_PM10 = 50.0                  # valoarea limita UE pe 24 h pentru PM10
FIT_MONTHS, TEST_MONTHS = range(1, 9), range(10, 13)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load("baselines", "06_baselines.py")
G = _load("gp", "07_gp_vs_baselines.py")

FEATS = ["x", "y", "lst", "doy_sin", "doy_cos", "dow", "idw", "city", "near", "n_known", "clim"]
GROUPS = {"vecini": ["idw", "city", "near", "n_known"], "lst": ["lst"],
          "calendar": ["doy_sin", "doy_cos", "dow", "clim"], "coord": ["x", "y"]}
AE_COLS = [f"ae{i:02d}" for i in range(64)]


def ae_pcs(emb):
    """Primele AE_PCS componente principale ale embedding-urilor AlphaEarth la statii.
    PCA e invatat pe grila de 500 m a orasului (fara etichete, independent de split),
    iar componentele sunt scalate la varianta 1 pe grila."""
    g = pd.read_csv(RAW / "alphaearth_grid_500m.csv")
    G_ = g[[f"A{i:02d}" for i in range(64)]].dropna().to_numpy()
    pca = PCA(AE_PCS, random_state=0).fit(G_)
    sd = pca.transform(G_).std(0)
    return pca.transform(emb) / sd, float(pca.explained_variance_ratio_.sum())


class GPEmb(G.DailyGP):
    """GP cu kernelul din 07 + componentele AlphaEarth ca dimensiuni statice, cu lungime proprie l_E:
    r^2 = |xy - xy'|^2 / l^2 + |e - e'|^2 / l_E^2. Coordonatele primite sunt [x, y, e_1..e_k]."""

    def __init__(self):
        super().__init__(use_lst=True)       # al 5-lea hiperparametru (l_E) refoloseste slotul lui l_LST

    def _kernel(self, th, xa, xb, la, lb):
        c, s2, l, tau2 = np.exp(th[:4])
        d = xa[..., :, None, :] - xb[..., None, :, :]
        d2 = (d[..., :2] ** 2).sum(-1) / l ** 2 + (d[..., 2:] ** 2).sum(-1) / np.exp(th[4]) ** 2
        r = np.sqrt(3 * d2)
        return c + s2 * (1 + r) * np.exp(-r)


# ---------------------------------------------------------------- modele
def features(Yv, L, xy, days, known, emb=None):
    idw, city, near, nk = B.neighbour_feats(Yv, known, xy)
    S = Yv.shape[1]
    doy = np.repeat(days.day_of_year.to_numpy()[:, None], S, 1)
    dow = np.repeat(days.day_of_week.to_numpy()[:, None], S, 1)
    X0 = np.repeat(xy[None], len(days), 0)
    F = dict(x=X0[..., 0], y=X0[..., 1], lst=L, doy_sin=np.sin(2 * np.pi * doy / 365.25),
             doy_cos=np.cos(2 * np.pi * doy / 365.25), dow=dow, idw=idw, city=city, near=near,
             n_known=nk, clim=B.clim(Yv, known, days))
    if emb is not None:
        for i, c in enumerate(AE_COLS):
            F[c] = np.repeat(emb[None, :, i], len(days), 0)
    return F


def rf_predict(Yv, F, cols, fit_mask, test_mask, seed):
    X = np.stack([F[c] for c in cols], -1)
    Xtr, Xte = X[fit_mask], X[test_mask]
    with np.errstate(all="ignore"):
        mu = np.nan_to_num(np.nanmean(Xtr, axis=0))
    Xtr, Xte = np.where(np.isnan(Xtr), mu, Xtr), np.where(np.isnan(Xte), mu, Xte)
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5,
                               n_jobs=-1, random_state=seed).fit(Xtr, Yv[fit_mask])
    p = np.full(Yv.shape, np.nan)
    p[test_mask] = rf.predict(Xte)
    return p


def gp_predict(Yv, L, xy, known, fit_mask, test_mask, use_lst):
    gp = (GPEmb() if use_lst == "ae" else G.DailyGP(use_lst)).fit(Yv, fit_mask, xy, L)
    m, sd = gp.predict(Yv, known, test_mask, xy, L)
    return m, sd, gp.params()


def run_methods(Yv, L, xy, days, known, fit_mask, test_mask, seed, gp=True):
    F = features(Yv, L, xy, days, known)
    preds = {"Medie oraș (zi)": F["city"], "IDW": F["idw"],
             "RF (A)": rf_predict(Yv, F, FEATS, fit_mask, test_mask, seed)}
    sds = {}
    if gp:
        for name, use_lst in (("GP (coord)", False), ("GP (coord+LST)", True)):
            preds[name], sds[name], _ = gp_predict(Yv, L, xy, known, fit_mask, test_mask, use_lst)
    return preds, sds, F


def to_cells(Yv, stations, days, test_mask, preds, sds, extra):
    ti, si = np.where(test_mask)
    df = pd.DataFrame(dict(station_id=np.array(stations)[si], date=days[ti].date, y=Yv[ti, si], **extra))
    for m, p in preds.items():
        df[m] = p[ti, si]
    z = np.log1p(Yv[ti, si])
    for m, s in sds.items():
        mlat = np.log1p(df[m].to_numpy()) - s[ti, si] ** 2 / 2
        df[f"{m} |cov90"] = (np.abs(z - mlat) <= Z90 * s[ti, si]).astype(int)
    return df


# ---------------------------------------------------------------- statistica
def boot_table(cells, methods, ref, rng):
    """RMSE pe metoda (comasat pe statie-zile, mediat pe seed-uri) + Delta fata de `ref`,
    IC 95% bootstrap pe statii, aceleasi esantioane pentru toate metodele (pereche)."""
    st = np.array(sorted(cells.station_id.unique()))
    seeds = sorted(cells.seed.unique())
    sse = np.zeros((len(seeds), len(st), len(methods)))
    n = np.zeros((len(seeds), len(st)))
    for i, s in enumerate(seeds):
        c = cells[cells.seed == s]
        n[i] = c.groupby("station_id").size().reindex(st).fillna(0)
        for k, m in enumerate(methods):
            sse[i, :, k] = ((c[m] - c.y) ** 2).groupby(c.station_id).sum().reindex(st).fillna(0)

    def rmse_of(idx):
        return np.sqrt(sse[:, idx].sum(1) / np.maximum(n[:, idx].sum(1), 1)[:, None]).mean(0)

    point = rmse_of(np.arange(len(st)))
    boot = np.array([rmse_of(rng.integers(0, len(st), len(st))) for _ in range(N_BOOT)])
    kr = methods.index(ref)
    rows = []
    for k, m in enumerate(methods):
        d = boot[:, k] - boot[:, kr]
        rows.append(dict(method=m, rmse=point[k], rmse_lo=np.percentile(boot[:, k], 2.5),
                         rmse_hi=np.percentile(boot[:, k], 97.5), delta=point[k] - point[kr],
                         delta_lo=np.percentile(d, 2.5), delta_hi=np.percentile(d, 97.5)))
    return pd.DataFrame(rows), len(st), int(n[0].sum())


# ---------------------------------------------------------------- 1) cazuri nevazute
def unseen(target="pm10"):
    Yv, obs, L, xy, _, days, stations, _ = B.load(target)
    st = pd.read_csv(PROC / "stations.csv").drop_duplicates("station_id").set_index("station_id").loc[stations]
    r_km = np.hypot((st.longitude - CENTER[1]) * 111.32 * np.cos(np.radians(CENTER[0])),
                    (st.latitude - CENTER[0]) * 110.57).to_numpy()
    month = days.month.to_numpy()
    city_all = np.nanmean(np.where(obs, Yv, np.nan), axis=1)
    event = city_all >= EVENT_PM10
    cases = {
        "Referință: stații noi": dict(fit=lambda k: k, test=lambda o: o, folds=True),
        "Zonă nouă: periferia > 8 km": dict(folds=False),
        "Perioadă nouă: oct–dec (proxy an)": dict(fit=lambda k: k & np.isin(month, FIT_MONTHS)[:, None],
                                                  test=lambda o: o & np.isin(month, TEST_MONTHS)[:, None],
                                                  folds=True),
        "Eveniment: zile ≥ 50 µg/m³": dict(fit=lambda k: k & ~event[:, None],
                                           test=lambda o: o & event[:, None], folds=True),
    }
    all_cells, info = [], {}
    for case, cfg in cases.items():
        parts = []
        if not cfg["folds"]:                                   # o singura impartire geografica
            te_st = r_km >= R_PERIF_KM
            known, test = obs & ~te_st[None, :], obs & te_st[None, :]
            for seed in SEEDS[:1]:
                p, s, _ = run_methods(Yv, L, xy, days, known, known, test, seed)
                parts.append(to_cells(Yv, stations, days, test, p, s, dict(seed=seed)))
            info[case] = dict(n_train_st=int((~te_st).sum()), n_test_st=int(te_st.sum()))
        else:
            for seed in SEEDS:
                fold = G.folds_for_seed(stations, seed)
                for f in range(N_FOLDS):
                    te_st = fold == f
                    known = obs & ~te_st[None, :]
                    test = cfg["test"](obs & te_st[None, :])
                    if not test.any():
                        continue
                    p, s, _ = run_methods(Yv, L, xy, days, known, cfg["fit"](known), test, seed)
                    parts.append(to_cells(Yv, stations, days, test, p, s, dict(seed=seed, fold=f)))
        c = pd.concat(parts, ignore_index=True)
        c["case"] = case
        all_cells.append(c)
        print(f"  {case}: {len(c)} statie-zile x seed", flush=True)
    info["event_days"] = [str(d.date()) for d in days[event]]
    info["n_event_days"] = int(event.sum())

    rows = []
    rng = np.random.default_rng(0)
    for c in all_cells:
        methods = [m for m in c.columns if m in ("Medie oraș (zi)", "IDW", "RF (A)", "GP (coord)",
                                                 "GP (coord+LST)")]
        tab, n_st, n_cells = boot_table(c, methods, "IDW", rng)
        tab["case"] = c.case.iloc[0]
        tab["n_test_stations"], tab["n_station_days"] = n_st, n_cells
        tab["mean_y"] = c[c.seed == c.seed.iloc[0]].y.mean()
        tab["nrmse_pct"] = 100 * tab.rmse / tab.mean_y
        tab["coverage90"] = [c[f"{m} |cov90"].mean() if f"{m} |cov90" in c else np.nan for m in methods]
        rows.append(tab)
    out = pd.concat(rows, ignore_index=True)
    return out[["case", "method", "n_test_stations", "n_station_days", "mean_y", "rmse", "rmse_lo", "rmse_hi",
                "nrmse_pct", "delta", "delta_lo", "delta_hi", "coverage90"]], info


# ---------------------------------------------------------------- 2) ablatie pe surse
ABLATIONS = [
    # nume, ce se scoate din retea (known), ce coloane scoate RF, varianta GP, ce coloane adauga RF
    ("Complet", None, [], True, []),
    ("− senzorii low-cost (3, necalibrați)", "lowcost", [], True, []),
    ("− jumătate din stațiile de antrenare", "half", [], True, []),
    ("− vecinii din aceeași zi (rețeaua)", None, GROUPS["vecini"], None, []),
    ("− LST Landsat", None, GROUPS["lst"], False, []),
    ("− calendar + climatologie", None, GROUPS["calendar"], None, []),
    ("− coordonate", None, GROUPS["coord"], None, []),
    # sursa ADAUGATA (aici Delta < 0 = ajuta): RF cu 64-d AlphaEarth in loc de LST, GP cu 3 PC in loc de LST
    ("AlphaEarth în loc de LST", None, GROUPS["lst"], "ae", AE_COLS),
]


def ablation(target):
    Yv, obs, L, xy, _, days, stations, emb = B.load(target)
    ablations = ABLATIONS if emb is not None else [a for a in ABLATIONS if a[3] != "ae"]
    xy_ae = np.c_[xy, ae_pcs(emb)[0]] if emb is not None else None
    lowcost = pd.read_csv(PROC / "stations.csv").drop_duplicates("station_id").set_index("station_id") \
        .loc[stations, "type"].eq("low-cost").to_numpy()
    parts = []
    for seed in SEEDS:
        fold = G.folds_for_seed(stations, seed)
        rng = np.random.default_rng(seed)
        for f in range(N_FOLDS):
            te_st = fold == f
            test = obs & te_st[None, :]
            if not test.any():
                continue
            known_full = obs & ~te_st[None, :]
            cache, cols = {}, {}
            tr_idx = np.where(~te_st)[0]
            half = np.zeros(len(stations), bool)
            half[rng.choice(tr_idx, len(tr_idx) // 2, replace=False)] = True
            for name, net, drop, gp_lst, add in ablations:
                known = known_full
                if net == "lowcost":
                    known = known_full & ~lowcost[None, :]
                elif net == "half":
                    known = known_full & half[None, :]
                key = net or "full"
                if key not in cache:
                    cache[key] = features(Yv, L, xy, days, known, emb)
                F = cache[key]
                rf_cols = [c for c in FEATS if c not in drop] + add
                cols[f"{name}|RF (A)"] = rf_predict(Yv, F, rf_cols, known, test, seed)
                if net is not None or name == "Complet":
                    cols[f"{name}|IDW"] = F["idw"]
                if gp_lst is not None:
                    cols[f"{name}|GP"] = gp_predict(Yv, L, xy_ae if gp_lst == "ae" else xy,
                                                    known, known, test, gp_lst)[0]
            ti, si = np.where(test)
            df = pd.DataFrame(dict(seed=seed, fold=f, station_id=np.array(stations)[si], y=Yv[ti, si]))
            for k, p in cols.items():
                df[k] = p[ti, si]
            parts.append(df)
            print(f"  ablatie {target} seed {seed} fold {f}", flush=True)
    cells = pd.concat(parts, ignore_index=True)
    rows = []
    rng = np.random.default_rng(1)
    for model in ("RF (A)", "GP", "IDW"):
        full = f"Complet|{model}"
        ms = [c for c in cells.columns if c.endswith(f"|{model}")]
        tab, n_st, _ = boot_table(cells, ms, full, rng)
        tab["target"], tab["model"] = target, model
        tab["ablation"] = tab.method.str.split("|").str[0]
        rows.append(tab)
    out = pd.concat(rows, ignore_index=True)
    out["n_stations"], out["n_lowcost"] = len(stations), int(lowcost.sum())
    return out[["target", "model", "ablation", "n_stations", "n_lowcost", "rmse", "rmse_lo", "rmse_hi",
                "delta", "delta_lo", "delta_hi"]]


# ---------------------------------------------------------------- figura
def figure(u, path):
    cases = list(dict.fromkeys(u.case))
    methods = ["Medie oraș (zi)", "IDW", "RF (A)", "GP (coord)", "GP (coord+LST)"]
    colors = ["#8A9099", "#1B2A41", "#4C7A9E", "#C8702A", "#E3A869"]
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.16
    for k, (m, col) in enumerate(zip(methods, colors)):
        s = u[u.method == m].set_index("case").reindex(cases)
        x = np.arange(len(cases)) + (k - 2) * w
        ax.bar(x, s.nrmse_pct, w, color=col, label=m)
        err = 100 * np.vstack([s.rmse - s.rmse_lo, s.rmse_hi - s.rmse]) / s.mean_y.to_numpy()
        ax.errorbar(x, s.nrmse_pct, yerr=err, fmt="none", ecolor="#333333", capsize=2, lw=0.8)
    ax.set_xticks(np.arange(len(cases)), [c.replace(": ", ":\n") for c in cases], fontsize=8)
    ax.set_ylabel("RMSE relativ (% din media PM10)")
    ax.set_title("PM10 în stații ascunse pe cazuri nevăzute · IC 95% bootstrap pe stații", fontsize=10)
    ax.grid(axis="y", ls="--", alpha=.4)
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("== cazuri nevazute (pm10) ==")
    u, info = unseen("pm10")
    print("== ablatie ==")
    a = pd.concat([ablation(t) for t in ("pm10", "pm25")], ignore_index=True)
    num_u = u.select_dtypes("number").columns.drop(["n_test_stations", "n_station_days"])
    u[num_u] = u[num_u].round(3)
    num_a = a.select_dtypes("number").columns.drop(["n_stations", "n_lowcost"])
    a[num_a] = a[num_a].round(3)
    u.to_csv(PROC / "cp4_unseen.csv", index=False)
    a.to_csv(PROC / "cp4_ablation.csv", index=False)
    (PROC / "cp4_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    FIG.mkdir(exist_ok=True)
    figure(u, FIG / "fig_cp4_unseen.png")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(u.to_string(index=False))
    print(a.to_string(index=False))
    print(json.dumps({k: v for k, v in info.items() if k != "event_days"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
