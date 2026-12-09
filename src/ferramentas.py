"""Ferramentas de análise que o modelo de linguagem pode chamar.

Três ferramentas:
- estatisticas_poco: estatísticas de amplitude e cobertura do caliper de um poço;
- comparar_pocos: compara dois poços em uma métrica;
- feicoes_intervalo: fração da área com feições de baixa amplitude em um intervalo
  de profundidade, pelo limiar de Otsu do poço (pseudo-rótulo do trabalho base).

As duas primeiras usam só a tabela dados/pocos.csv (números do trabalho base).
A terceira lê a imagem normalizada e a profundidade de cada linha (.npy) no Google Drive.
"""
import os
import numpy as np
import pandas as pd

from src import config

METRICAS = {
    "mediana": ("amp_mediana_db", "dB"),
    "p1": ("amp_p1_db", "dB"),
    "p99": ("amp_p99_db", "dB"),
    "cobertura_bsc": ("cobertura_bsc_pct", "%"),
    "profundidade_inicial": ("prof_ini_m", "m"),
    "profundidade_final": ("prof_fim_m", "m"),
    "linhas": ("linhas", "linhas"),
}

_tabela = None
_zonas = None
_imagens = {}


def tabela():
    global _tabela
    if _tabela is None:
        _tabela = pd.read_csv(os.path.join(config.DIR_DADOS, "pocos.csv")).set_index("poco")
    return _tabela


def zonas_excluidas():
    global _zonas
    if _zonas is None:
        _zonas = pd.read_csv(os.path.join(config.DIR_DADOS, "zonas_excluidas_D1.csv"))
    return _zonas


def _validar_poco(poco):
    if poco not in tabela().index:
        raise ValueError(f"Poço desconhecido: {poco!r}. Poços válidos: {', '.join(config.POCOS)}.")


def estatisticas_poco(poco):
    _validar_poco(poco)
    t = tabela().loc[poco]
    return {
        "poco": poco,
        "linhas": int(t["linhas"]),
        "profundidade_m": [float(t["prof_ini_m"]), float(t["prof_fim_m"])],
        "amplitude_db": {"p1": float(t["amp_p1_db"]), "mediana": float(t["amp_mediana_db"]),
                         "p99": float(t["amp_p99_db"])},
        "cobertura_bsc_pct": float(t["cobertura_bsc_pct"]),
    }


def comparar_pocos(poco_a, poco_b, metrica):
    _validar_poco(poco_a)
    _validar_poco(poco_b)
    if metrica not in METRICAS:
        raise ValueError(f"Métrica desconhecida: {metrica!r}. Métricas válidas: {', '.join(METRICAS)}.")
    coluna, unidade = METRICAS[metrica]
    va = float(tabela().loc[poco_a, coluna])
    vb = float(tabela().loc[poco_b, coluna])
    return {"metrica": metrica, "unidade": unidade, poco_a: va, poco_b: vb,
            "diferenca_a_menos_b": round(va - vb, 4),
            "maior": poco_a if va > vb else (poco_b if vb > va else "empate")}


def _imagem(poco):
    """Carrega a imagem do poço em [0, 1], com a reamostragem D2 e a normalização D3."""
    if poco in _imagens:
        return _imagens[poco]
    arq_img = os.path.join(config.DIR_IMAGENS, config.PADRAO_IMAGEM.format(poco=poco))
    arq_prof = os.path.join(config.DIR_IMAGENS, config.PADRAO_PROF.format(poco=poco))
    for arq in (arq_img, arq_prof):
        if not os.path.exists(arq):
            raise FileNotFoundError(f"Arquivo não encontrado: {arq}. Confira DIR_IMAGENS em src/config.py.")
    x = np.load(arq_img, mmap_mode="r")
    prof = np.load(arq_prof).astype(np.float64)
    if len(prof) != x.shape[0]:
        raise ValueError(f"{poco}: {x.shape[0]} linhas na imagem e {len(prof)} profundidades.")
    _imagens[poco] = (x, prof)
    return _imagens[poco]


def feicoes_intervalo(poco, prof_ini, prof_fim):
    _validar_poco(poco)
    prof_ini, prof_fim = float(prof_ini), float(prof_fim)
    if prof_fim <= prof_ini:
        raise ValueError("A profundidade final deve ser maior que a inicial.")
    t = tabela().loc[poco]
    ini, fim = float(t["prof_ini_m"]), float(t["prof_fim_m"])
    if prof_ini < ini or prof_fim > fim:
        raise ValueError(f"Intervalo fora da imagem do poço ({ini:.2f} a {fim:.2f} m).")
    avisos = []
    z = zonas_excluidas()
    for _, r in z[z["poco"] == poco].iterrows():
        if prof_ini < r["prof_fim_m"] and prof_fim > r["prof_ini_m"]:
            avisos.append(f"O intervalo toca a zona excluída {r['prof_ini_m']:.2f}–{r['prof_fim_m']:.2f} m ({r['descricao']}).")
    x, prof = _imagem(poco)
    # Convertendo profundidade em posição de linha pela profundidade de cada linha
    sel = np.where((prof >= prof_ini) & (prof <= prof_fim))[0]
    if len(sel) == 0:
        raise ValueError("Nenhuma linha da imagem no intervalo pedido.")
    trecho = np.asarray(x[sel[0]:sel[-1] + 1], dtype=np.float32)
    validos = np.isfinite(trecho)
    mascara = (trecho < float(t["limiar_otsu_norm"])) & validos
    from scipy import ndimage
    _, regioes = ndimage.label(mascara)
    frac = float(mascara.sum() / max(1, validos.sum()))
    return {"poco": poco, "intervalo_m": [prof_ini, prof_fim], "linhas": int(trecho.shape[0]),
            "fracao_area_feicao": round(frac, 4), "regioes": int(regioes),
            "limiar_otsu": float(t["limiar_otsu_norm"]), "avisos": avisos}


FERRAMENTAS = {
    "estatisticas_poco": estatisticas_poco,
    "comparar_pocos": comparar_pocos,
    "feicoes_intervalo": feicoes_intervalo,
}


def executar(chamada):
    """Executa uma chamada no formato {"ferramenta": nome, "argumentos": {...}}."""
    nome = chamada.get("ferramenta")
    if nome is None:
        return {"resposta": "Pergunta fora do escopo das ferramentas."}
    if nome not in FERRAMENTAS:
        raise ValueError(f"Ferramenta desconhecida: {nome!r}.")
    return FERRAMENTAS[nome](**chamada.get("argumentos", {}))
