# Dois SLM locais de tamanhos diferentes como interface em linguagem natural para imagens acústicas de poço

> Trabalho final da disciplina **ELE2030 – Estudo Orientado** · Mestrado em Engenharia Elétrica (Sistemas Inteligentes) · PUC-Rio · 2026.2

## Resumo

Este trabalho compara dois modelos de linguagem de pesos abertos, de tamanhos diferentes, numa tarefa de **chamada de ferramentas**: transformar uma pergunta em português numa chamada JSON a uma de três ferramentas de análise de imagens acústicas de poço.

- **V0 (referência):** `Qwen/Qwen3-4B-Instruct-2507` (~4 bilhões de parâmetros).
- **V1 (proposta):** `Qwen/Qwen3-1.7B` (~1,7 bilhão de parâmetros).

Os dois modelos rodam no Google Colab, sem API paga. A pergunta de pesquisa é: o modelo menor escolhe a ferramenta e os argumentos tão bem quanto o maior? A comparação usa um conjunto fixo de 32 perguntas (gold set), intervalo de confiança de Wilson (95%) e teste de McNemar.

As ferramentas usam os dados e as saídas do trabalho base de **ELE2346 – Deep Learning** (segmentação binária de feições de baixa amplitude nas imagens do [WAID](https://github.com/petrobras/waid), da PETROBRAS). Este trabalho mede a chamada de ferramenta, e não a qualidade da segmentação.

## Estrutura

```
estudo_orientado/
├── src/
│   ├── config.py        # caminhos, poços e modelos
│   ├── ferramentas.py   # estatisticas_poco, comparar_pocos, feicoes_intervalo
│   ├── prompt.py        # prompt de sistema (igual para V0 e V1)
│   ├── executar.py      # carga do modelo e geração (decodificação determinística)
│   └── avaliacao.py     # leitura do JSON, gabarito, Wilson e McNemar
├── dados/
│   ├── gold_set.json            # 32 perguntas de teste e 12 de ajuste, com o JSON esperado
│   ├── pocos.csv                # estatísticas por poço (do trabalho base)
│   └── zonas_excluidas_D1.csv   # zonas de artefato excluídas no trabalho base
├── notebooks/
│   └── 01_experimento.ipynb     # execução completa no Colab
├── resultados/                  # saídas brutas, avaliação, métricas e McNemar
└── docs/                        # relatório final (.docx)
```

## Como executar (Google Colab)

1. Copie a pasta do projeto para `MyDrive/puc_pel_mel_sit/estudo_orientado/`.
2. Abra `notebooks/01_experimento.ipynb` no Colab, com GPU (T4 ou superior).
3. Execute as células em ordem. Os resultados ficam em `resultados/`.

A ferramenta `feicoes_intervalo` lê dois arquivos por poço do trabalho base, em `MyDrive/puc_pel_mel_sit/waid/data/processed/npy/`: a imagem normalizada (`<poço>_norm.npy`) e a profundidade de cada linha (`<poço>_prof_rs.npy`). As outras duas ferramentas usam só `dados/pocos.csv`.

## Métricas

| Métrica | Definição |
|---|---|
| JSON válido | Saída que contém um objeto JSON com o campo `ferramenta` |
| Ferramenta correta | Nome da ferramenta igual ao gabarito (ou `null` fora do escopo) |
| **Argumentos corretos** | Ferramenta e todos os argumentos iguais ao gabarito (métrica principal) |
| Latência | Segundos por pergunta |
| Memória | Pico de memória de GPU (GB) |

## Resultados

Execução em 08/12/2026, Google Colab, GPU Tesla T4, Transformers 5.24. Conjunto de teste com 32 perguntas.

| Métrica | V0 · Qwen3-4B-Instruct-2507 | V1 · Qwen3-1.7B |
|---|---|---|
| JSON válido | 100,0% | 100,0% |
| **Argumentos corretos** | **96,9%** (31/32; IC 95%: 84,3–99,4) | **87,5%** (28/32; IC 95%: 71,9–95,0) |
| Latência média por pergunta | 4,02 s | 2,64 s |
| Pico de memória de GPU | 8,20 GB | 3,55 GB |

- **McNemar exato:** b = 3 (só V0 acerta), c = 0 (só V1 acerta), p = 0,25. A diferença não é significativa para α = 0,05, mas o teste tem pouco poder com 32 perguntas.
- **Custo:** a V1 é 34% mais rápida e usa 57% menos memória de GPU.
- **Erros:** concentrados em poços inexistentes (girafa10, jaguar12) e em perguntas próximas da descrição de outra ferramenta. A validação de argumentos das ferramentas barrou 3 dos 4 erros da V1.

Os arquivos completos estão em `resultados/`. O relatório está em `docs/ELE2030_relatorio_final.docx`.

## Uso de ferramentas de IA

Assistente de IA usado para apoio ao código e à revisão do texto. Decisões, experimentos e conclusões são do autor.

## Licenças e atribuição

- Código: [Apache License 2.0](LICENSE). Ver também [NOTICE](NOTICE).
- Dados: WAID/PETROBRAS, licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Os dados não fazem parte deste repositório.
- Modelos: Qwen3 (Alibaba), licença Apache 2.0, obtidos no Hugging Face.

## Autor

**Jorge Alberto Avelino de Souza** – Mestrado em Engenharia Elétrica, PUC-Rio
Orientador: Prof. Dr. Marco Aurélio Cavalcanti Pacheco · Disciplina: Estudo Orientado · Professor: Dr. Leonardo Alfredo Forero Mendoza