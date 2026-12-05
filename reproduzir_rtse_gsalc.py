"""
Reprodução dos experimentos RTSE no dataset UCI Gas Sensor Array Low-Concentration (GSA-LC).

Uso (Google Colab ou local):
    !pip install aeon pyriemann          # no Colab
    !python reproduzir_rtse_gsalc.py --csv gsalc.csv
Opções:
    --repeats N      número de repetições do 5-fold estratificado (padrão 20 = 100 folds; sementes 0..N-1)
    --skip-rocket    pula ROCKET/MiniROCKET, também na concentração não vista (passos lentos, ~15 min em CPU)
    --skip-svm       pula o SVM-RBF com busca interna de hiperparâmetros (~15-20 min com 2 CPUs, como no Colab)
    --out PASTA      onde salvar os CSVs (padrão: pasta atual)

Arquivos gerados (todos os números do artigo saem deles):
    resumo_resultados.csv              Tabelas 2 e 3 (média, desvio, F1 macro, acurácia por concentração)
    resultados_por_fold.csv            acurácia e F1 de cada método em cada um dos 100 folds (Fig. 1b)
    testes_estatisticos.csv            Tabela 4 (t pareado e t reamostrado corrigido, ambos com Holm)
    concentracao_nao_vista.csv         Tabela 5 (treino em duas concentrações, teste na terceira)
    controle_pre_exposicao.csv         controle da Seção 4.1 (RTSE aplicado só aos 300 s antes do gás)

O arquivo gsalc.csv vem do zip do UCI (https://doi.org/10.24432/C5CK6F): 90 linhas,
coluna 1 = gás, coluna 2 = concentração, depois 10 sensores x 900 pontos (blocos de 900 por sensor).
Os números do artigo saem exatamente com Python 3.13, NumPy 2.3.5, SciPy 1.16.3, scikit-learn 1.6.1,
pandas 2.2.3, pyriemann 0.12 e aeon 1.6.0 (Google Colab). Com SciPy 1.17.1 e scikit-learn 1.9.1 tudo se
repete, menos duas florestas aleatórias da Tabela 2, que mudam menos de 0,3 ponto percentual.
"""
import argparse
import pathlib
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from pyriemann.tangentspace import TangentSpace

warnings.filterwarnings("ignore", message="Convergence not reached")
CONCS = ["50ppb", "100ppb", "200ppb"]
RTSE_NAME = "RTSE (proposto)"


# ----------------------------------------------------------------------------- dados
def load_gsalc(csv_path):
    df = pd.read_csv(csv_path, header=None)
    gas = df.iloc[:, 0].astype(str).str.strip().values
    conc = df.iloc[:, 1].astype(str).str.strip().values
    X = df.iloc[:, 2:].to_numpy(dtype=float).reshape(len(df), 10, 900)
    classes = np.array(sorted(set(gas)))
    y = np.searchsorted(classes, gas)
    return X, y, conc, classes


def make_folds(y, seeds):
    out = []
    for r in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=r)
        for f, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            out.append((r, f, tr, te))
    return out


# ----------------------------------------------------------------------------- pré-processamento
def preprocess(X, drift="linear", fit_win=(150, 299), onset=300, sg_win=21):
    """Média de 2 pontos (remove a alternância par/ímpar do sensor S1) -> remoção, por amostra e sensor,
    da tendência (reta) ou da média da linha de base -> resposta relativa na janela de exposição ->
    suavização Savitzky-Golay (21 s, ordem 2). Devolve (resposta, derivada) com 599 pontos."""
    Xs = (X[..., :-1] + X[..., 1:]) / 2.0
    T = Xs.shape[-1]
    t = np.arange(T, dtype=float)
    a, b = fit_win
    seg = Xs[..., a:b].reshape(-1, b - a)
    if drift == "linear":
        A = np.vstack([t[a:b], np.ones(b - a)]).T
        coef = np.linalg.lstsq(A, seg.T, rcond=None)[0]
        trend = (np.outer(coef[0], t) + coef[1][:, None]).reshape(Xs.shape)
    else:
        trend = np.repeat(seg.mean(1)[:, None], T, axis=1).reshape(Xs.shape)
    R = ((Xs - trend) / trend[..., onset:onset + 1])[..., onset:]
    if sg_win:
        R = savgol_filter(R, sg_win, 2, axis=-1)
    dR = savgol_filter(R, 21, 2, deriv=1, axis=-1)
    return np.ascontiguousarray(R), np.ascontiguousarray(dR)


def rtse_input(X):
    """Entrada sem nível absoluto: 10 canais com tendência removida + 10 canais com média removida,
    primeiros 300 s de exposição."""
    R, _ = preprocess(X, drift="linear")
    Rm, _ = preprocess(X, drift="mean")
    return np.ascontiguousarray(np.concatenate([R[..., :300], Rm[..., :300]], axis=1))


# ----------------------------------------------------------------------------- RTSE
class RiemannTS(BaseEstimator, TransformerMixin):
    """Matriz de segundo momento entre canais -> shrinkage -> normalização pelo traço ->
    vetor no espaço tangente (métrica afim-invariante) na média de Riemann do treino."""

    def __init__(self, groups=((0, 10),), windows=((0, 300),), centered=False, shrink=1e-3,
                 trace_norm=True, metric="riemann", chan_scale=True):
        self.groups, self.windows, self.centered, self.shrink = groups, windows, centered, shrink
        self.trace_norm, self.metric, self.chan_scale = trace_norm, metric, chan_scale

    def _covs(self, Z):
        out = []
        for g0, g1 in self.groups:
            for w0, w1 in self.windows:
                S = Z[:, g0:g1, w0:w1]
                if self.chan_scale:
                    S = S / self.scale_[None, g0:g1, None]
                if self.centered:
                    S = S - S.mean(-1, keepdims=True)
                C = np.einsum("nct,ndt->ncd", S, S) / S.shape[-1]
                n = C.shape[1]
                tr = np.trace(C, axis1=1, axis2=2)
                C = (1 - self.shrink) * C + self.shrink * (tr / n)[:, None, None] * np.eye(n)
                if self.trace_norm:
                    C = C / np.trace(C, axis1=1, axis2=2)[:, None, None]
                out.append(C)
        return out

    def fit(self, Z, y=None):
        self.scale_ = np.sqrt((Z ** 2).mean(axis=(0, 2))) + 1e-12
        self.ts_ = [TangentSpace(metric=self.metric).fit(C) for C in self._covs(Z)]
        return self

    def transform(self, Z):
        return np.hstack([ts.transform(C) for ts, C in zip(self.ts_, self._covs(Z))])


def ts_logreg():
    return make_pipeline(RiemannTS(), StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


class RTSE(BaseEstimator, ClassifierMixin):
    """Média das probabilidades de dois modelos tangente+LogReg: canais 0-9 (tendência removida)
    e canais 10-19 (média removida)."""

    def fit(self, Z, y):
        self.models_ = [ts_logreg().fit(Z[:, s], y) for s in (slice(0, 10), slice(10, 20))]
        self.classes_ = self.models_[0].classes_
        return self

    def predict_proba(self, Z):
        return np.mean([m.predict_proba(Z[:, s]) for m, s in zip(self.models_, (slice(0, 10), slice(10, 20)))], axis=0)

    def predict(self, Z):
        return self.classes_[self.predict_proba(Z).argmax(1)]


def ridge():
    return make_pipeline(StandardScaler(with_mean=False), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)))


# ----------------------------------------------------------------------------- avaliação
def summarize(name, recs, preds):
    R = pd.DataFrame(recs)
    P = pd.DataFrame(preds)
    ok = P.y == P.yhat
    byc = ok.groupby(P.conc).mean() * 100
    row = dict(metodo=name, acuracia=R.acc.mean() * 100, dp=R.acc.std(ddof=1) * 100, f1_macro=R.f1.mean() * 100,
               **{f"acc_{c}": byc.get(c, np.nan) for c in CONCS})
    print(f"{name:45s} {row['acuracia']:6.2f} ± {row['dp']:5.2f} | F1 {row['f1_macro']:6.2f} | "
          + " ".join(f"{c} {row['acc_' + c]:5.1f}" for c in CONCS), flush=True)
    return row


def evaluate(name, fit_predict, folds, y, conc):
    recs, preds = [], []
    for r, f, tr, te in folds:
        yp = fit_predict(tr, te, r)
        recs.append(dict(metodo=name, seed=r, fold=f, acc=accuracy_score(y[te], yp), f1=f1_score(y[te], yp, average="macro")))
        preds += [dict(metodo=name, seed=r, fold=f, idx=int(i), y=int(y[i]), yhat=int(p), conc=conc[i]) for i, p in zip(te, yp)]
    return summarize(name, recs, preds), recs


# ----------------------------------------------------------------------------- partes adicionadas
def svm_rbf_fit_predict(Xf, y):
    """SVM-RBF na série achatada: padronização -> PCA (90, 95 ou 99% da variância) -> SVC, com C e gamma
    escolhidos por busca em grade com 5-fold estratificado interno (semente da repetição externa)."""
    grid = {"pca__n_components": [0.90, 0.95, 0.99], "svc__C": [1, 10, 100, 1000], "svc__gamma": ["scale", 1e-4, 1e-3]}

    def fp(tr, te, r):
        pipe = Pipeline([("sc", StandardScaler()), ("pca", PCA(svd_solver="full")), ("svc", SVC(kernel="rbf"))])
        gs = GridSearchCV(pipe, grid, cv=StratifiedKFold(5, shuffle=True, random_state=r), n_jobs=-1)
        return gs.fit(Xf[tr], y[tr]).predict(Xf[te])
    return fp


def preexposure_control(X, y, conc, folds):
    """Controle: o RTSE aplicado só aos 300 s antes do gás. O início serve de referência (no lugar de
    150-299 s) e o resto faz o papel da exposição; sem gás, acerto acima do acaso vem da deriva."""
    Xb = X[..., :300]
    rows = []
    for ref_end in (50, 100, 150, 200):
        Rt, _ = preprocess(Xb, drift="linear", fit_win=(0, ref_end - 1), onset=ref_end)
        Rm, _ = preprocess(Xb, drift="mean", fit_win=(0, ref_end - 1), onset=ref_end)
        Z = np.ascontiguousarray(np.concatenate([Rt, Rm], axis=1))
        variants = [("RTSE", lambda tr, te, r, Z=Z: RTSE().fit(Z[tr], y[tr]).predict(Z[te]))]
        if ref_end == 150:
            variants += [("só versão trend", lambda tr, te, r, Z=Rt: ts_logreg().fit(Z[tr], y[tr]).predict(Z[te])),
                         ("só versão mean", lambda tr, te, r, Z=Rm: ts_logreg().fit(Z[tr], y[tr]).predict(Z[te]))]
        for vname, fp in variants:
            row, _ = evaluate(f"controle {vname}, ref 0-{ref_end - 1} s", fp, folds, y, conc)
            rows.append(dict(modelo=vname, referencia=f"0-{ref_end - 1} s", pseudo_exposicao=f"{ref_end}-298 s",
                             amostras=Z.shape[-1], acuracia=row["acuracia"], dp=row["dp"]))
    return pd.DataFrame(rows)


def paired_tests(per_fold, n_samples, ref=RTSE_NAME, k=5):
    """RTSE contra cada método nos mesmos folds: t pareado e t reamostrado corrigido
    (Nadeau e Bengio, 2003; Bouckaert e Frank, 2004), com Holm sobre as comparações."""
    F = pd.DataFrame(per_fold)
    a = F[F.metodo == ref].set_index(["seed", "fold"]).acc.sort_index()
    r = a.index.get_level_values(0).nunique()
    n_te = n_samples // k
    n_tr = n_samples - n_te
    rows = []
    for m in [m for m in F.metodo.unique() if m != ref]:
        b = F[F.metodo == m].set_index(["seed", "fold"]).acc.reindex(a.index)
        d = (a - b).values
        t, p = stats.ttest_rel(a.values, b.values)
        t_c = d.mean() / np.sqrt((1 / (k * r) + n_te / n_tr) * d.var(ddof=1))
        p_c = 2 * stats.t.sf(abs(t_c), k * r - 1)
        rows.append(dict(comparacao=f"RTSE vs {m}", delta_pp=d.mean() * 100, p_pareado=p, p_corrigido=p_c,
                         melhor=int((d > 1e-12).sum()), empate=int((np.abs(d) <= 1e-12).sum()), pior=int((d < -1e-12).sum())))
    S = pd.DataFrame(rows)

    def holm(p):
        p = np.asarray(p, dtype=float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
        for rank, i in enumerate(o):
            run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1.0, run)
        return adj
    S["p_pareado_holm"] = holm(S.p_pareado)
    S["p_corrigido_holm"] = holm(S.p_corrigido)
    return S


def unseen_concentration(X, ZE, y, conc, with_kernels=True):
    """Treino em duas concentrações, teste na terceira (uma divisão por concentração)."""
    rows = []
    feats = {}
    if with_kernels:
        from aeon.transformations.collection.convolution_based import MiniRocket, Rocket
        Xg = np.ascontiguousarray((X - X.mean(axis=(0, 2), keepdims=True)) / X.std(axis=(0, 2), keepdims=True))
        feats = {"ROCKET (normalização padrão por série)": Rocket(n_kernels=10000, random_state=0, n_jobs=-1).fit_transform(X),
                 "ROCKET (z-score por sensor, mantém nível)": Rocket(n_kernels=10000, normalise=False, random_state=0, n_jobs=-1).fit_transform(Xg),
                 "ROCKET (mesma entrada do RTSE)": Rocket(n_kernels=10000, normalise=False, random_state=0, n_jobs=-1).fit_transform(ZE)}
    for c in CONCS:
        tr, te = np.where(conc != c)[0], np.where(conc == c)[0]
        rows.append(dict(metodo=RTSE_NAME, teste=c, acuracia=accuracy_score(y[te], RTSE().fit(ZE[tr], y[tr]).predict(ZE[te])) * 100))
        for m, F in feats.items():
            rows.append(dict(metodo=m, teste=c, acuracia=accuracy_score(y[te], ridge().fit(F[tr], y[tr]).predict(F[te])) * 100))
        if with_kernels:
            mr = MiniRocket(random_state=0, n_jobs=-1).fit(X[tr])
            rows.append(dict(metodo="MiniROCKET (série bruta)", teste=c,
                             acuracia=accuracy_score(y[te], ridge().fit(mr.transform(X[tr]), y[tr]).predict(mr.transform(X[te]))) * 100))
    L = pd.DataFrame(rows).pivot(index="metodo", columns="teste", values="acuracia")[CONCS]
    L["media"] = L.mean(axis=1)
    return L


# ----------------------------------------------------------------------------- execução
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="gsalc.csv")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--skip-rocket", action="store_true")
    ap.add_argument("--skip-svm", action="store_true")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, y, conc, classes = load_gsalc(args.csv)
    print(f"dados: {X.shape} | classes: {list(classes)}")
    folds = make_folds(y, range(args.repeats))
    ZE = rtse_input(X)
    rows, per_fold = [], []

    # 1) Confundimento: só a linha de base (0-299 s), antes de qualquer gás
    Bs = (X[:, :, :300][..., :-1] + X[:, :, :300][..., 1:]) / 2
    tt = np.arange(Bs.shape[-1])
    level = Bs.mean(-1)
    slope = np.polyfit(tt, Bs.reshape(-1, Bs.shape[-1]).T, 1)[0].reshape(len(X), 10)
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    rf = lambda: RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1)
    print("\n--- linha de base apenas (acaso = 16,7%) ---")
    for fname, F in [("nível", level), ("inclinação", slope), ("nível + inclinação", np.c_[level, slope])]:
        for mname, mk in [("LogReg", lr), ("RandomForest", rf)]:
            row, _ = evaluate(f"linha de base: {fname} | {mname}", lambda tr, te, r: mk().fit(F[tr], y[tr]).predict(F[te]), folds, y, conc)
            rows.append(row)

    # 1b) Controle: o RTSE aplicado só ao sinal anterior ao gás
    print("\n--- controle: RTSE só nos 300 s antes do gás ---")
    preexposure_control(X, y, conc, folds).round(2).to_csv(out / "controle_pre_exposicao.csv", index=False)

    # 2) Método proposto
    print("\n--- método proposto ---")
    t0 = time.time()
    row, recs = evaluate(RTSE_NAME, lambda tr, te, r: RTSE().fit(ZE[tr], y[tr]).predict(ZE[te]), folds, y, conc)
    rows.append(row); per_fold += recs
    print(f"  ({time.time() - t0:.0f} s)")

    # 3) Baselines (lentos)
    if not args.skip_rocket:
        from aeon.transformations.collection.convolution_based import MiniRocket, Rocket
        print("\n--- baselines ---")
        Xg = np.ascontiguousarray((X - X.mean(axis=(0, 2), keepdims=True)) / X.std(axis=(0, 2), keepdims=True))
        for name, inp, norm in [("ROCKET (normalização padrão por série)", X, True),
                                ("ROCKET (z-score por sensor, mantém nível)", Xg, False),
                                ("ROCKET (mesma entrada do RTSE)", ZE, False)]:
            cache = {}
            def fp(tr, te, r, inp=inp, norm=norm, cache=cache):
                if r not in cache:
                    cache.clear()
                    cache[r] = Rocket(n_kernels=10000, normalise=norm, random_state=r, n_jobs=-1).fit_transform(inp)
                Z = cache[r]
                return ridge().fit(Z[tr], y[tr]).predict(Z[te])
            row, recs = evaluate(name, fp, folds, y, conc)
            rows.append(row); per_fold += recs
        def fp_mini(tr, te, r):
            mr = MiniRocket(random_state=r, n_jobs=-1).fit(X[tr])
            return ridge().fit(mr.transform(X[tr]), y[tr]).predict(mr.transform(X[te]))
        row, recs = evaluate("MiniROCKET (série bruta)", fp_mini, folds, y, conc)
        rows.append(row); per_fold += recs

    if not args.skip_svm:
        print("\n--- SVM-RBF ---")
        t0 = time.time()
        row, recs = evaluate("SVM-RBF (série achatada)", svm_rbf_fit_predict(X.reshape(len(X), -1), y), folds, y, conc)
        rows.append(row); per_fold += recs
        print(f"  ({time.time() - t0:.0f} s)")

    # 4) Testes pareados nos mesmos folds
    if len({r["metodo"] for r in per_fold}) > 1:
        S = paired_tests(per_fold, len(y))
        S.to_csv(out / "testes_estatisticos.csv", index=False)
        with pd.option_context("display.float_format", "{:.3g}".format, "display.width", 200):
            print("\n--- testes (Holm sobre as comparações) ---\n" + S.to_string(index=False))

    # 5) Concentração não vista: treino em duas, teste na terceira
    print("\n--- concentração não vista ---")
    L = unseen_concentration(X, ZE, y, conc, with_kernels=not args.skip_rocket)
    L.round(1).to_csv(out / "concentracao_nao_vista.csv")
    print(L.round(1).to_string())

    pd.DataFrame(rows).round(2).to_csv(out / "resumo_resultados.csv", index=False)
    pd.DataFrame(per_fold).to_csv(out / "resultados_por_fold.csv", index=False)
    print(f"\nCSV salvos em {out.resolve()}")


if __name__ == "__main__":
    main()
