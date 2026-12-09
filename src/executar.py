"""Execução de um modelo aberto (Hugging Face) sobre as perguntas do gold set."""
import gc
import time

import pandas as pd

from src import config
from src.prompt import mensagens


def carregar_modelo(nome):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # bfloat16 só em GPUs com suporte nativo (Ampere ou mais nova); na T4, float16
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    tok = AutoTokenizer.from_pretrained(nome)
    try:
        modelo = AutoModelForCausalLM.from_pretrained(nome, dtype=dtype, device_map="cuda")
    except TypeError:
        # Transformers anterior à 4.56 usa torch_dtype
        modelo = AutoModelForCausalLM.from_pretrained(nome, torch_dtype=dtype, device_map="cuda")
    modelo.eval()
    return tok, modelo


def gerar(tok, modelo, pergunta):
    import torch
    texto = tok.apply_chat_template(mensagens(pergunta), tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
    entrada = tok(texto, return_tensors="pt").to(modelo.device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        saida = modelo.generate(**entrada, max_new_tokens=config.MAX_NOVOS_TOKENS, do_sample=False,
                                temperature=None, top_p=None, top_k=None,
                                pad_token_id=tok.pad_token_id or tok.eos_token_id)
    torch.cuda.synchronize()
    lat = time.perf_counter() - t0
    novos = saida[0, entrada["input_ids"].shape[1]:]
    return tok.decode(novos, skip_special_tokens=True), lat, int(len(novos))


def rodar(versao, gold):
    """Roda uma versão (V0 ou V1) em todas as perguntas e devolve um DataFrame."""
    import torch
    nome = config.MODELOS[versao]
    tok, modelo = carregar_modelo(nome)
    torch.cuda.reset_peak_memory_stats()
    # Aquecendo o modelo com uma pergunta de ajuste (fora das métricas)
    gerar(tok, modelo, gold[gold["conjunto"] == "ajuste"].iloc[0]["pergunta"])
    linhas = []
    for _, g in gold.iterrows():
        texto, lat, ntok = gerar(tok, modelo, g["pergunta"])
        linhas.append({"id": g["id"], "versao": versao, "modelo": nome, "texto": texto,
                       "latencia_s": round(lat, 4), "tokens_gerados": ntok,
                       "memoria_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)})
    del modelo, tok
    gc.collect()
    torch.cuda.empty_cache()
    return pd.DataFrame(linhas)
