"""Leitura do JSON gerado, comparação com o gabarito, métricas e teste de McNemar."""
import json
import math
import re

import numpy as np
import pandas as pd
from scipy import stats

TOL = 0.01  # tolerância para números (m)


def extrair_json(texto):
    """Devolve o primeiro objeto JSON do texto, ou None se não houver JSON válido."""
    if texto is None:
        return None
    t = re.sub(r"<think>.*?</think>", "", str(texto), flags=re.S)
    t = re.sub(r"```(?:json)?", "", t)
    inicio = t.find("{")
    while inicio != -1:
        nivel = 0
        for i in range(inicio, len(t)):
            if t[i] == "{":
                nivel += 1
            elif t[i] == "}":
                nivel -= 1
                if nivel == 0:
                    try:
                        obj = json.loads(t[inicio:i + 1])
                        return obj if isinstance(obj, dict) else None
                    except json.JSONDecodeError:
                        break
        inicio = t.find("{", inicio + 1)
    return None


def _nulo(v):
    return v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none"))


def _valor_igual(a, b):
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        try:
            return abs(float(a) - float(b)) <= TOL
        except (TypeError, ValueError):
            return False
    return a == b


def comparar(esperado, obtido):
    """Compara a chamada gerada com a esperada. Devolve três indicadores 0/1."""
    r = {"json_valido": int(obtido is not None and "ferramenta" in obtido),
         "ferramenta_correta": 0, "argumentos_corretos": 0}
    if not r["json_valido"]:
        return r
    f_esp, f_obt = esperado.get("ferramenta"), obtido.get("ferramenta")
    if _nulo(f_esp):
        r["ferramenta_correta"] = int(_nulo(f_obt))
        r["argumentos_corretos"] = r["ferramenta_correta"]
        return r
    r["ferramenta_correta"] = int(f_obt == f_esp)
    if not r["ferramenta_correta"]:
        return r
    a_esp = esperado.get("argumentos", {})
    a_obt = obtido.get("argumentos", {})
    if not isinstance(a_obt, dict):
        return r
    if f_esp == "comparar_pocos":
        # A ordem dos dois poços não importa
        ok = ({a_obt.get("poco_a"), a_obt.get("poco_b")} == {a_esp["poco_a"], a_esp["poco_b"]}
              and a_obt.get("metrica") == a_esp["metrica"] and set(a_obt) == set(a_esp))
    else:
        ok = set(a_obt) == set(a_esp) and all(_valor_igual(a_esp[k], a_obt[k]) for k in a_esp)
    r["argumentos_corretos"] = int(ok)
    return r


def wilson(k, n, z=1.96):
    """Intervalo de confiança de Wilson (95%) para uma proporção k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z ** 2 / n
    centro = (p + z ** 2 / (2 * n)) / den
    meia = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (max(0.0, centro - meia), min(1.0, centro + meia))


def mcnemar(acerto_v0, acerto_v1):
    """Teste de McNemar pareado. b = só V0 acerta; c = só V1 acerta."""
    v0 = np.asarray(acerto_v0, dtype=int)
    v1 = np.asarray(acerto_v1, dtype=int)
    b = int(((v0 == 1) & (v1 == 0)).sum())
    c = int(((v0 == 0) & (v1 == 1)).sum())
    a = int(((v0 == 1) & (v1 == 1)).sum())
    d = int(((v0 == 0) & (v1 == 0)).sum())
    n = b + c
    p_exato = float(stats.binomtest(min(b, c), n, 0.5).pvalue) if n > 0 else 1.0
    chi2 = (abs(b - c) - 1) ** 2 / n if n > 0 else 0.0
    p_chi2 = float(stats.chi2.sf(chi2, 1)) if n > 0 else 1.0
    return {"a_ambos_acertam": a, "b_so_V0": b, "c_so_V1": c, "d_ambos_erram": d,
            "chi2_corrigido": round(chi2, 4), "p_chi2": round(p_chi2, 4), "p_exato": round(p_exato, 4),
            "significativo_alfa_005": bool(p_exato < 0.05)}


def avaliar(gold, saidas):
    """gold: DataFrame do gold set; saidas: DataFrame com colunas id, versao, texto, latencia_s, memoria_gb."""
    linhas = []
    esp = gold.set_index("id")
    for _, s in saidas.iterrows():
        g = esp.loc[s["id"]]
        obt = extrair_json(s["texto"])
        r = comparar(g["esperado"], obt)
        linhas.append({"id": s["id"], "versao": s["versao"], "conjunto": g["conjunto"], "categoria": g["categoria"],
                       **r, "latencia_s": s["latencia_s"], "memoria_gb": s["memoria_gb"],
                       "chamada_obtida": json.dumps(obt, ensure_ascii=False) if obt is not None else ""})
    return pd.DataFrame(linhas)


def metricas(av, conjunto="teste"):
    """Tabela de métricas por versão, com IC 95% de Wilson."""
    d = av[av["conjunto"] == conjunto]
    out = []
    for v, g in d.groupby("versao"):
        n = len(g)
        linha = {"versao": v, "n": n}
        for m in ("json_valido", "ferramenta_correta", "argumentos_corretos"):
            k = int(g[m].sum())
            lo, hi = wilson(k, n)
            linha[m] = round(k / n, 4)
            linha[m + "_ic95"] = f"{lo:.3f}–{hi:.3f}"
        linha["latencia_media_s"] = round(g["latencia_s"].mean(), 3)
        linha["memoria_pico_gb"] = round(g["memoria_gb"].max(), 2)
        out.append(linha)
    return pd.DataFrame(out)


def por_categoria(av, conjunto="teste"):
    d = av[av["conjunto"] == conjunto]
    return d.pivot_table(index="categoria", columns="versao", values="argumentos_corretos", aggfunc="mean").round(3)
