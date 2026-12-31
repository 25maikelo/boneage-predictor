"""Comparación de A (exp 102) y B (exp 103) según docs/specs/doctorado/protocolo_comparacion.md (T6).

Lee las predicciones por imagen (datos/interna_*.json y experiments/<n>/{validation,mex-validation}/plot_data.json)
y escribe datos/comparacion.json y datos/por_imagen.json (compactos; las cifras legibles van en informe.md).
"""
import json
import os
import sys

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, RAIZ)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from config.paths import MEX_CSV, VALIDATION_CSV  # noqa: E402

MODELOS = {"A": 102, "B": 103, "publicado": 27}
DATOS = os.path.join(RAIZ, "results/07_reentrenamiento/datos")
GRUPOS = [(0, 60, "0–5 a"), (60, 120, "5–10 a"), (120, 168, "10–14 a"), (168, 228, "14–19 a")]


def predicciones(conjunto, exp):
    if conjunto == "interna":
        d = json.load(open(os.path.join(DATOS, f"interna_{exp}.json")))
    else:
        carpeta = "validation" if conjunto == "rsna" else "mex-validation"
        d = json.load(open(os.path.join(RAIZ, "experiments", str(exp), carpeta, "plot_data.json")))["scatter"]
    return pd.DataFrame({"id": list(map(str, d["ids"])), "real": d["trues"], "pred": d["preds"]}).set_index("id")


def metricas(err, n_total):
    return {"n": int(len(err)), "sin_procesar": int(n_total - len(err)), "mae": float(np.abs(err).mean()),
            "sesgo": float(err.mean()), "de": float(err.std(ddof=1)),
            "dentro_6": float((np.abs(err) <= 6).mean() * 100), "dentro_12": float((np.abs(err) <= 12).mean() * 100)}


def pareada(ea, eb):
    """B − A sobre el error absoluto: Wilcoxon de dos colas e IC 95 % por bootstrap pareado (10,000, semilla 42)."""
    d = (np.abs(eb) - np.abs(ea)).to_numpy()
    rng = np.random.default_rng(42)
    medias = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10_000)])
    lo, hi = np.percentile(medias, [2.5, 97.5])
    p = float(wilcoxon(np.abs(eb), np.abs(ea)).pvalue)
    if p < 0.05 and hi < 0 and d.mean() <= -1:
        veredicto = "mejora"
    elif p < 0.05 and lo > 0 and d.mean() >= 1:
        veredicto = "empeora"
    else:
        veredicto = "sin diferencia demostrada"
    return {"n": int(len(d)), "dif_mae": float(d.mean()), "ic95": [float(lo), float(hi)], "p_wilcoxon": p,
            "significativa": p < 0.05, "veredicto": veredicto}


def main():
    totales = {"interna": None, "rsna": len(pd.read_csv(VALIDATION_CSV)), "mex": len(pd.read_csv(MEX_CSV))}
    resultado, filas = {}, []
    for conjunto, total in totales.items():
        p = {m: predicciones(conjunto, e) for m, e in MODELOS.items()}
        total = total or len(p["A"])
        r = {"metricas": {m: metricas(df["pred"] - df["real"], total) for m, df in p.items()}}
        comunes = p["A"].index.intersection(p["B"].index)
        a, b = p["A"].loc[comunes], p["B"].loc[comunes]
        r["pareada_B_vs_A"] = pareada(a["pred"] - a["real"], b["pred"] - b["real"])
        r["solo_uno"] = {"A": sorted(set(p["A"].index) - set(comunes)), "B": sorted(set(p["B"].index) - set(comunes))}
        por_img = pd.DataFrame({"conjunto": conjunto, "real": a["real"], **{f"pred_{m}": p[m]["pred"] for m in p}})
        por_img["err_A"], por_img["err_B"] = por_img["pred_A"] - por_img["real"], por_img["pred_B"] - por_img["real"]
        por_img["B_menos_A"] = por_img["err_B"].abs() - por_img["err_A"].abs()
        r["por_edad"] = []
        for lo, hi, nombre in GRUPOS:
            g = por_img[(por_img["real"] >= lo) & (por_img["real"] < hi)]
            if len(g):
                r["por_edad"].append({"grupo": nombre, "n": len(g), "mae_A": float(g["err_A"].abs().mean()),
                                      "mae_B": float(g["err_B"].abs().mean()),
                                      "mejor_B": g["B_menos_A"].idxmin(), "peor_B": g["B_menos_A"].idxmax()})
        resultado[conjunto] = r
        filas.append(por_img.reset_index())
    v = [resultado[c]["pareada_B_vs_A"]["veredicto"] for c in ("rsna", "mex")]
    resultado["conclusion"] = "empeora" if "empeora" in v else "mejora" if v == ["mejora"] * 2 else "sin diferencia demostrada"
    with open(os.path.join(DATOS, "comparacion.json"), "w") as f:
        json.dump(resultado, f, separators=(",", ":"), ensure_ascii=False)
    pd.concat(filas).round(3).to_json(os.path.join(DATOS, "por_imagen.json"), orient="split", index=False)
    print("conclusion:", resultado.pop("conclusion"))
    for conjunto, r in resultado.items():
        m, c = r["metricas"], r["pareada_B_vs_A"]
        print(conjunto, {k: round(v["mae"], 2) for k, v in m.items()}, f"B−A {c['dif_mae']:+.2f}",
              [round(x, 2) for x in c["ic95"]], f"p={c['p_wilcoxon']:.3g}", c["veredicto"])


if __name__ == "__main__":
    main()
