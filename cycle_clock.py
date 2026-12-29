"""Economic cycle clock.

Do credit-supply and liquidity conditions predict credit-spread moves over the next 12 months?

Targets
    y_chg     forward 12-month change in the credit spread, log-%
    y_stress  1 if the spread rises by more than STRESS_THRESHOLD log-% at any point in the next 12 months

Every model is scored against a spread-only baseline (mean reversion) on a fixed
train/validation/test split and on blocked cross-validation, both with purge gaps.
"""
import argparse
import contextlib
import io
import os
import warnings
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.stattools import adfuller, grangercausalitytests, kpss

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

HORIZON = 12                    # months
TRAIN_END, VAL_END = "2006-12-31", "2014-12-31"
N_BLOCKS = 5                    # eras held out in blocked cross-validation
RIDGE_ALPHA, RIDGE_C = 10.0, 0.1
STRESS_THRESHOLD = 30.0         # log-% (about +35% relative widening)
SPREAD_SERIES, SPREAD_FALLBACK = "BAMLH0A0HYM2", "BAA10Y"
MIN_SPREAD_START = "1998-01-01"  # use the fallback if the primary series starts later than this
LAG_M2, LAG_SLOOS = 1, 2        # publication lags, months
FEATURES = ["spread", "d_spread", "d_sloos", "m2_yoy", "curve"]
BASELINE = ["spread"]
LOOSE_PCT, TIGHT_PCT = 33, 67   # percentile cutoffs for the descriptive regime label
GRANGER_MAXLAG = 4             # quarters


@dataclass(frozen=True)
class Task:
    title: str
    kind: str       # "reg" or "clf"
    target: str


TASKS = [Task("Forward 12m spread change", "reg", "y_chg"),
         Task("Spread stress flag", "clf", "y_stress")]


# ---------------------------------------------------------------- data
def fred(series_id: str) -> pd.Series:
    key = os.environ.get("FRED_API_KEY")
    if key:
        r = requests.get("https://api.stlouisfed.org/fred/series/observations",
                         params={"series_id": series_id, "api_key": key, "file_type": "json"}, timeout=30)
        r.raise_for_status()
        obs = pd.DataFrame(r.json()["observations"])
        s = pd.Series(pd.to_numeric(obs["value"], errors="coerce").values, index=pd.to_datetime(obs["date"]))
    else:
        df = pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}",
                         index_col=0, parse_dates=True)
        s = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    return s.dropna().rename(series_id)


def monthly(s: pd.Series, how: str, lag: int = 0) -> pd.Series:
    """Daily -> monthly mean, quarterly -> carried forward; shifted by the publication lag."""
    m = s.resample("MS").mean() if how == "mean" else s.resample("MS").last().ffill()
    return m.shift(lag)


def make_targets(spread: pd.Series) -> pd.DataFrame:
    log_s = np.log(spread)
    fwd = pd.concat([log_s.shift(-k) for k in range(1, HORIZON + 1)], axis=1)
    complete = fwd.notna().all(axis=1)
    y_chg = 100 * (fwd.iloc[:, -1] - log_s)
    y_peak = 100 * (fwd.max(axis=1) - log_s)
    y_stress = (y_peak > STRESS_THRESHOLD).astype(float).where(complete)
    return pd.DataFrame({"y_chg": y_chg, "y_stress": y_stress})


def load_raw() -> dict:
    spread, spread_id = fred(SPREAD_SERIES), SPREAD_SERIES
    if spread.index.min() > pd.Timestamp(MIN_SPREAD_START):
        spread, spread_id = fred(SPREAD_FALLBACK), SPREAD_FALLBACK
    print(f"Spread series: {spread_id} (history from {spread.index.min():%Y-%m-%d})")
    return {"spread": spread, "sloos": fred("DRTSCILM"), "m2": fred("M2SL"),
            "curve": fred("T10Y2Y"), "usrec": fred("USREC")}


def build_features(raw: dict):
    """Returns the modelling frame (features + targets) and the monthly levels used for the current reading."""
    spread = monthly(raw["spread"], "mean")
    sloos = monthly(raw["sloos"], "ffill", LAG_SLOOS)
    m2 = monthly(raw["m2"], "mean", LAG_M2)
    levels = pd.DataFrame({"spread": spread, "sloos": sloos, "m2_yoy": 100 * np.log(m2).diff(12),
                           "curve": monthly(raw["curve"], "mean")})
    X = levels.assign(d_spread=spread.diff(6), d_sloos=sloos.diff(12))[FEATURES]
    data = pd.concat([X, make_targets(spread)], axis=1).dropna()
    return data, levels


def split(data: pd.DataFrame):
    def start_after(end):
        return (pd.Timestamp(end) + pd.DateOffset(months=HORIZON + 1)).to_period("M").to_timestamp()
    return (data.loc[:TRAIN_END],
            data.loc[start_after(TRAIN_END):VAL_END],
            data.loc[start_after(VAL_END):])


# ---------------------------------------------------------------- diagnostics
def stationarity(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df:
        adf_p = adfuller(df[c], autolag="AIC")[1]                  # H0: unit root
        kpss_p = kpss(df[c], regression="c", nlags="auto")[1]      # H0: stationary
        verdict = ("stationary" if adf_p < 0.05 and kpss_p > 0.05
                   else "unit-root-like" if adf_p >= 0.05 and kpss_p <= 0.05 else "mixed")
        rows.append({"var": c, "ADF_p": adf_p, "KPSS_p": kpss_p, "verdict": verdict})
    return pd.DataFrame(rows).set_index("var").round(3)


def vif(df: pd.DataFrame) -> pd.Series:
    Z = sm.add_constant((df - df.mean()) / df.std())
    return pd.Series([variance_inflation_factor(Z.values, i + 1) for i in range(df.shape[1])],
                     index=df.columns).round(2)


def univariate(df: pd.DataFrame) -> pd.DataFrame:
    """Overlapping 12m windows make these p-values optimistic; use them for screening only."""
    flag = df["y_stress"] == 1
    rows = []
    for c in FEATURES:
        rho, p_rho = stats.spearmanr(df[c], df["y_chg"])
        t, p_t = stats.ttest_ind(df.loc[flag, c], df.loc[~flag, c], equal_var=False)
        p_u = stats.mannwhitneyu(df.loc[flag, c], df.loc[~flag, c])[1]
        rows.append({"var": c, "rho_chg": rho, "p_rho": p_rho, "t_stress": t, "p_t": p_t, "p_mwu": p_u})
    return pd.DataFrame(rows).set_index("var").round(3)


def residual_tests(res) -> None:
    r = res.resid
    print(f"Residuals: Jarque-Bera p={jarque_bera(r)[1]:.3f}, Shapiro p={stats.shapiro(r)[1]:.3f}, "
          f"Durbin-Watson={durbin_watson(r):.2f}, Ljung-Box(12) p={acorr_ljungbox(r, lags=[12])['lb_pvalue'].iloc[0]:.3f}, "
          f"Breusch-Pagan p={het_breuschpagan(r, res.model.exog)[1]:.3f}")


def coef_table(res, odds: bool = False) -> pd.DataFrame:
    ci = res.conf_int()
    t = pd.DataFrame({"coef": res.params, "se": res.bse, "stat": res.tvalues, "p": res.pvalues,
                      "ci_low": ci[0], "ci_high": ci[1]})
    if odds:
        t["odds_ratio"] = np.exp(t["coef"])
    return t.round(3)


def joint_wald_p(res) -> float:
    return float(res.wald_test(np.eye(len(res.params))[1:], scalar=True).pvalue)


# ---------------------------------------------------------------- models
def fit_sm(kind: str, y: pd.Series, Z: pd.DataFrame):
    """OLS or logit with HAC errors (overlapping targets). Returns None if the fit fails."""
    hac = {"cov_type": "HAC", "cov_kwds": {"maxlags": HORIZON}}
    X = sm.add_constant(Z)
    try:
        if kind == "reg":
            return sm.OLS(y, X).fit(**hac)
        res = sm.Logit(y, X).fit(disp=0, maxiter=200, **hac)
        return res if np.all(np.isfinite(res.params)) else None
    except Exception:
        return None


class Fit:
    """Full model (OLS/logit), ridge on the same features, and the spread-only baseline."""

    def __init__(self, df: pd.DataFrame, target: str, kind: str):
        self.kind = kind
        self.name = "OLS" if kind == "reg" else "Logit"
        self.mu, self.sd = df[FEATURES].mean(), df[FEATURES].std()
        self.bench = df[target].mean()
        y, Z = df[target], self._z(df, FEATURES)
        self.full = fit_sm(kind, y, Z)
        self.base = fit_sm(kind, y, self._z(df, BASELINE))
        self.ridge = (Ridge(alpha=RIDGE_ALPHA) if kind == "reg"
                      else LogisticRegression(C=RIDGE_C, max_iter=5000)).fit(Z, y)

    def _z(self, d, cols):
        return (d[cols] - self.mu[cols]) / self.sd[cols]

    @staticmethod
    def _sm_predict(res, Z, fallback):
        if res is None:
            return fallback
        return np.asarray(res.predict(sm.add_constant(Z, has_constant="add").values))

    def predict(self, d: pd.DataFrame) -> dict:
        Z = self._z(d, FEATURES)
        ridge = self.ridge.predict(Z) if self.kind == "reg" else self.ridge.predict_proba(Z)[:, 1]
        return {self.name: self._sm_predict(self.full, Z, ridge),
                "Ridge": ridge,
                "SpreadOnly": self._sm_predict(self.base, self._z(d, BASELINE), np.full(len(d), self.bench))}


def score(y, preds: dict, kind: str, bench: float) -> pd.DataFrame:
    """skill = 1 - MSE / MSE(spread-only). For regression the MSE is the forecast error,
    for the stress flag it is the Brier score. Positive skill means the model beats mean reversion alone."""
    y = np.asarray(y, float)
    mse = {k: np.mean((p - y) ** 2) for k, p in preds.items()}
    ref = np.mean((bench - y) ** 2)
    rows = {}
    for k, p in preds.items():
        row = {"skill": 1 - mse[k] / mse["SpreadOnly"]}
        if kind == "reg":
            row["R2_oos"] = 1 - mse[k] / ref
            row["IC"] = stats.spearmanr(p, y)[0] if np.std(p) > 0 else np.nan
        else:
            row["BSS"] = 1 - mse[k] / ref
            row["AUC"] = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
        rows[k] = row
    return pd.DataFrame(rows).T.round(3)


def rank_metric(kind: str) -> str:
    return "IC" if kind == "reg" else "AUC"


def blocked_folds(data: pd.DataFrame):
    """Hold out one contiguous era at a time; train on the rest minus a 12m purge on each side."""
    for ix in np.array_split(np.arange(len(data)), N_BLOCKS):
        test = data.iloc[ix]
        lo, hi = test.index[0], test.index[-1]
        purged = (data.index >= lo - pd.DateOffset(months=HORIZON)) & (data.index <= hi + pd.DateOffset(months=HORIZON))
        yield data[~purged], test, f"{lo:%Y-%m}..{hi:%Y-%m}"


def blocked_cv(data: pd.DataFrame, task: Task):
    rows, oof = [], {}
    metric = rank_metric(task.kind)
    for train, test, label in blocked_folds(data):
        if train[task.target].nunique() < 2:
            continue
        fit = Fit(train, task.target, task.kind)
        preds = fit.predict(test)
        sc = score(test[task.target], preds, task.kind, fit.bench)
        row = {"era": label}
        for m in (fit.name, "Ridge"):
            row[f"{m}_skill"], row[f"{m}_{metric}"] = sc.loc[m, "skill"], sc.loc[m, metric]
        rows.append(row)
        for m in (fit.name, "SpreadOnly"):
            oof.setdefault(m, pd.Series(np.nan, index=data.index)).loc[test.index] = preds[m]
    table = pd.DataFrame(rows).set_index("era")
    table.loc["MEAN"] = table.mean()
    return table.round(3), oof


def predict_cols(train: pd.DataFrame, test: pd.DataFrame, target: str, kind: str, cols: list) -> np.ndarray:
    mu, sd = train[cols].mean(), train[cols].std()
    z = lambda d: (d[cols] - mu) / sd
    res = fit_sm(kind, train[target], z(train))
    if res is None:
        return np.full(len(test), train[target].mean())
    return np.asarray(res.predict(sm.add_constant(z(test), has_constant="add").values))


def ablation(data: pd.DataFrame, sessions, task: Task) -> pd.DataFrame:
    """Skill vs the spread-only baseline when a single variable is added to it."""
    train, val, test = sessions
    trval = pd.concat([train, val])
    specs = {f"+ {c}": BASELINE + [c] for c in FEATURES if c not in BASELINE}
    specs["all features"] = FEATURES

    def skill(tr, te, cols):
        y = te[task.target].values.astype(float)
        p = predict_cols(tr, te, task.target, task.kind, cols)
        p0 = predict_cols(tr, te, task.target, task.kind, BASELINE)
        return 1 - np.mean((p - y) ** 2) / np.mean((p0 - y) ** 2)

    rows = {}
    for name, cols in specs.items():
        cv = [skill(tr, te, cols) for tr, te, _ in blocked_folds(data) if tr[task.target].nunique() > 1]
        rows[name] = {"validation": skill(train, val, cols), "test": skill(trval, test, cols),
                      "cv_mean": np.mean(cv), "cv_eras_won": f"{sum(s > 0 for s in cv)}/{len(cv)}"}
    return pd.DataFrame.from_dict(rows, orient="index")


def ordinal(x: float) -> str:
    n = int(round(x))
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def current_reading(levels: pd.DataFrame) -> None:
    """Descriptive only: where each variable sits against its own history. Not a forecast."""
    hist = levels.dropna()
    last = hist.iloc[-1]
    pct = {c: (hist[c] <= last[c]).mean() * 100 for c in hist}
    labels = {"spread": "Credit spread (%)", "sloos": "Bank tightening, net % (SLOOS)",
              "m2_yoy": "M2 growth, YoY %", "curve": "Yield curve, 10y-2y (pp)"}
    table = pd.DataFrame({"latest": last.round(2), "percentile": pd.Series(pct).round(0)})
    table.index = [labels[c] for c in table.index]
    avail, price = pct["sloos"], pct["spread"]
    band = lambda p, low, mid, high: low if p <= LOOSE_PCT else high if p >= TIGHT_PCT else mid
    print(f"\nCurrent reading (information date {hist.index[-1]:%Y-%m}, percentiles vs history since {hist.index[0]:%Y})")
    print(table)
    print(f"Credit availability: {band(avail, 'easy', 'neutral', 'restrictive')} "
          f"({ordinal(avail)} percentile of bank tightening)")
    print(f"Credit price: {band(price, 'cheap', 'neutral', 'expensive')} "
          f"({ordinal(price)} percentile of the spread)")


def lead_lag(raw: dict, sloos_shift: int) -> pd.DataFrame:
    """Granger tests on quarterly changes, at reference dates (no publication lags).
    A SLOOS survey dated in quarter Q asks about the previous three months, but banks answer with
    knowledge up to the survey date, so its true timing sits between Q-1 (sloos_shift=-1) and Q (0).
    Cell = p-value that the first variable helps predict the second, beyond the second's own past."""
    q = pd.DataFrame({
        "sloos": raw["sloos"].resample("QS").last().shift(sloos_shift),
        "spread": 100 * np.log(raw["spread"].resample("QS").mean()),
        "m2": 100 * np.log(raw["m2"].resample("QS").mean()),
    }).dropna()
    d = q.diff().dropna()
    pairs = [("sloos", "spread"), ("spread", "sloos"), ("m2", "sloos"),
             ("sloos", "m2"), ("m2", "spread"), ("spread", "m2")]
    rows = {}
    for cause, effect in pairs:
        with contextlib.redirect_stdout(io.StringIO()):     # older statsmodels versions print every test
            res = grangercausalitytests(d[[effect, cause]], maxlag=GRANGER_MAXLAG)
        rows[f"{cause} -> {effect}"] = {f"lag{k}": res[k][0]["ssr_ftest"][1] for k in range(1, GRANGER_MAXLAG + 1)}
    print(f"  quarterly observations: {len(d)} ({d.index[0]:%Y-%m} to {d.index[-1]:%Y-%m})")
    return pd.DataFrame(rows).T.round(3)


# ---------------------------------------------------------------- plots
def shade(ax, usrec):
    ax.fill_between(usrec.index, 0, 1, where=usrec.fillna(0).values > 0,
                    transform=ax.get_xaxis_transform(), color="grey", alpha=0.15, step="mid")


def draw_actual(ax, data, task):
    if task.kind == "reg":
        ax.plot(data.index, data[task.target], color="black", lw=1, label="actual")
    else:
        ax.step(data.index, data[task.target], color="black", lw=1, where="mid", label="actual")


def plot_predictions(task, data, usrec, sessions, fit_train, fit_final, path):
    train, val, test = sessions
    parts = [(train, fit_train.predict(train), "tab:blue", "train"),
             (val, fit_train.predict(val), "tab:orange", "validation"),
             (test, fit_final.predict(test), "tab:red", "test")]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for ax, name in zip(axes, [fit_train.name, "SpreadOnly"]):
        shade(ax, usrec)
        draw_actual(ax, data, task)
        for d, p, color, label in parts:
            ax.plot(d.index, p[name], color=color, lw=1.2, label=label)
        for end in (TRAIN_END, VAL_END):
            ax.axvline(pd.Timestamp(end), ls="--", color="grey", lw=0.8)
        ax.set_ylabel(name)
    axes[0].set_xlim(data.index[0], data.index[-1])
    axes[0].legend(loc="upper left", fontsize=8, ncol=4)
    axes[0].set_title(f"{task.title}: model vs spread-only baseline (grey = recessions)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coefficients(fits: dict, path):
    fig, axes = plt.subplots(1, len(fits), figsize=(11, 3.5))
    for ax, (task, fit) in zip(np.atleast_1d(axes), fits.items()):
        t = coef_table(fit.full).drop("const")
        ax.errorbar(t["coef"], range(len(t)), xerr=[t["coef"] - t["ci_low"], t["ci_high"] - t["coef"]],
                    fmt="o", capsize=4)
        ax.axvline(0, color="grey", ls="--")
        ax.set_yticks(range(len(t)), t.index)
        ax.set_title(f"{task.title} ({fit.name}, 95% CI)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_blocked_cv(oofs: dict, data, usrec, path):
    fig, axes = plt.subplots(len(oofs), 1, figsize=(11, 3.5 * len(oofs)), sharex=True)
    for ax, (task, oof) in zip(np.atleast_1d(axes), oofs.items()):
        shade(ax, usrec)
        draw_actual(ax, data, task)
        for (name, p), color in zip(oof.items(), ["tab:blue", "tab:green"]):
            ax.plot(p.index, p, color=color, lw=1.2, label=f"{name} (out-of-fold)")
        ax.set_title(task.title, fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
    np.atleast_1d(axes)[0].set_xlim(data.index[0], data.index[-1])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- run
def main(current_only: bool = False):
    raw = load_raw()
    data, levels = build_features(raw)
    usrec = raw["usrec"].resample("MS").last()
    current_reading(levels)
    if current_only:
        return
    sessions = split(data)
    train, val, test = sessions
    print("\nSessions")
    for name, d in zip(("train", "validation", "test"), sessions):
        print(f"  {name:<10} {d.index[0]:%Y-%m} to {d.index[-1]:%Y-%m}  n={len(d):<4} "
              f"stress rate={d['y_stress'].mean():.0%}  mean y_chg={d['y_chg'].mean():.1f}")

    print("\nStationarity (train)\n", stationarity(train[FEATURES + ["y_chg"]]))
    print("\nCorrelation (train)\n", train[FEATURES].corr().round(2))
    print("\nVIF (train)\n", vif(train[FEATURES]))
    print("\nUnivariate screening (train)\n", univariate(train))

    fits_train, oofs = {}, {}
    for task in TASKS:
        print(f"\n{'=' * 72}\n{task.title}\n{'=' * 72}")
        fit_tr = Fit(train, task.target, task.kind)
        fit_final = Fit(pd.concat([train, val]), task.target, task.kind)
        fits_train[task] = fit_tr

        res = fit_tr.full
        if res is None:
            print("Full model failed to converge on the training sample.")
        else:
            if task.kind == "reg":
                print(f"\nOLS, HAC(12) errors, standardized features: R2={res.rsquared:.3f} "
                      f"adjR2={res.rsquared_adj:.3f} joint Wald p={joint_wald_p(res):.3g} n={int(res.nobs)}")
                print(coef_table(res))
                residual_tests(res)
            else:
                print(f"\nLogit, HAC(12) errors, standardized features: pseudo-R2={res.prsquared:.3f} "
                      f"joint Wald p={joint_wald_p(res):.3g} n={int(res.nobs)}")
                print(coef_table(res, odds=True))
        print("\nRidge coefficients (standardized features)")
        coefs = fit_tr.ridge.coef_ if task.kind == "reg" else fit_tr.ridge.coef_[0]
        print(pd.Series(coefs, index=FEATURES).round(3).to_string())

        print("\nValidation (models fit on train)")
        print(score(val[task.target], fit_tr.predict(val), task.kind, fit_tr.bench))
        print("\nTest (models refit on train+validation)")
        print(score(test[task.target], fit_final.predict(test), task.kind, fit_final.bench))

        table, oof = blocked_cv(data, task)
        oofs[task] = oof
        print("\nBlocked cross-validation")
        print(table)
        mask = oof[fit_tr.name].notna()
        y = data.loc[mask, task.target]
        pooled = {m: float(stats.spearmanr(p[mask], y)[0] if task.kind == "reg" else roc_auc_score(y, p[mask]))
                  for m, p in oof.items()}
        print(f"Pooled out-of-fold {rank_metric(task.kind)}:", {m: round(v, 3) for m, v in pooled.items()})

        print("\nAblation: skill vs spread-only baseline when one variable is added to it")
        print(ablation(data, sessions, task).round(3))

        plot_predictions(task, data, usrec, sessions, fit_tr, fit_final, f"predictions_{task.target}.png")

    plot_coefficients({t: f for t, f in fits_train.items() if f.full is not None}, "coefficients.png")
    plot_blocked_cv(oofs, data, usrec, "blocked_cv.png")
    for shift, label in [(0, "SLOOS dated to the survey quarter"), (-1, "SLOOS dated to the quarter it describes")]:
        print(f"\nLead-lag, {label}: does the first variable help predict the second? (Granger p-values)")
        print(lead_lag(raw, shift))
    print("\nskill > 0: beats the spread-only baseline. IC and AUC measure ranking; R2_oos and BSS "
          "are measured against the training mean / base rate.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", action="store_true", help="print only the current reading")
    main(current_only=ap.parse_args().current)
