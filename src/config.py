"""Constantes compartilhadas pelo projeto ELE2030.

Os caminhos do Google Drive seguem o padrão do trabalho base (ELE2346).
Ajuste RAIZ e DIR_IMAGENS se as pastas tiverem outro nome no seu Drive.
"""
import os

# Pasta deste projeto (contém "src", "dados", "notebooks" e "resultados")
RAIZ = os.environ.get("ELE2030_RAIZ", "/content/drive/MyDrive/puc_pel_mel_sit/estudo_orientado")

# Pasta com as imagens .npy do trabalho base (uma por poço)
DIR_IMAGENS = os.environ.get("ELE2030_IMAGENS", "/content/drive/MyDrive/puc_pel_mel_sit/waid/data/processed/npy")

# Arquivos do trabalho base, por poço (após a reamostragem D2 e a normalização D3)
PADRAO_IMAGEM = "{poco}_norm.npy"      # imagem normalizada em [0, 1]
PADRAO_PROF = "{poco}_prof_rs.npy"     # profundidade (m) de cada linha da imagem

DIR_DADOS = os.path.join(RAIZ, "dados")
DIR_RESULTADOS = os.path.join(RAIZ, "resultados")

POCOS = ["antilope25", "antilope37", "botorosa47", "coala88", "tatu22"]

# Modelos comparados (pesos abertos, executados localmente no Colab)
MODELOS = {
    "V0": "Qwen/Qwen3-4B-Instruct-2507",  # referência (~4 bilhões de parâmetros)
    "V1": "Qwen/Qwen3-1.7B",              # proposta (~1,7 bilhão de parâmetros)
}

# Decodificação determinística
MAX_NOVOS_TOKENS = 160
