# Projeto Final – Análise de Dataset e Aplicação de Modelo de Machine Learning

Classificação de vinhos (Wine Dataset) com KNN, incluindo análise estatística, execução do modelo e 3 experimentos com novos parâmetros.

## Integrantes

| Nome | RA | GitHub |
|------|----|--------|
| Rafael Leite Firmino | 1493073 | Rafaeldigrei |
| Guilherme de Oliveira Ferreira | 1495460 | Guilherme-de-oliveira-ferreira |

## Links

- Notebook: [abrir](https://colab.research.google.com/drive/1JqaGiiaFzAGqfyMztx6yoCyyFwZra5Bq?usp=sharing)
- Relatório: [relatorio/relatorio.md](relatorio/relatorio.md)
- Apresentação: [apresentacao/apresentacao.pdf](apresentacao/apresentacao.pdf)
- Vídeo: [assistir](COLE_O_LINK_AQUI)

## Dataset

- **Nome:** Wine Dataset
- **Link:** https://archive.ics.uci.edu/dataset/109/wine
- **Contexto:** análises químicas de vinhos da mesma região da Itália, feitos com três cultivares de uva diferentes
- **Registros:** 178
- **Atributos:** 13 (todos numéricos)
- **Variável-alvo:** `target` (classe do vinho: 0, 1 ou 2)
- **Tipo de problema:** classificação

## Modelo utilizado

- **Modelo:** KNN (K-Nearest Neighbors)
- **Objetivo:** prever a cultivar do vinho a partir da composição química
- **Por que é adequado:** dados numéricos, dataset pequeno e vinhos da mesma cultivar tendem a ter composição parecida

## Resultados (resumo)

| Execução | Parâmetros | Acurácia | Precisão | Recall | F1 |
|----------|-----------|----------|----------|--------|----|
| Inicial | K=5, teste 30% | 0,722 | 0,722 | 0,719 | 0,717 |
| Experimento 1 | K=15 | 0,722 | 0,750 | 0,729 | 0,725 |
| Experimento 2 | K=5 + padronização | **0,944** | **0,944** | **0,952** | **0,944** |
| Experimento 3 | K=5, teste 20% | 0,806 | 0,802 | 0,805 | 0,802 |

## Conclusões

- Padronizar os dados foi a alteração de maior impacto: a acurácia subiu de 72,2% para 94,4%, porque o KNN usa distância e a prolina (valores na casa das centenas) dominava os demais atributos.
- Aumentar o K de 5 para 15 praticamente não alterou os resultados.
- Reduzir o teste para 20% mudou as métricas, mas o conjunto de teste ficou pequeno (36 vinhos) e diferente, então a comparação não é direta.
- Os atributos mais relacionados à classe foram *flavanoids*, *od280/od315* e *total_phenols*.

## Contribuições individuais

- **Rafael Leite Firmino:** PREENCHER
- **Guilherme de Oliveira Ferreira:** PREENCHER

## Como executar

1. Abra o notebook no Google Colab pelo link acima.
2. Execute as células em ordem (*Ambiente de execução → Executar tudo*). Não é preciso baixar nada: o dataset vem com a biblioteca scikit-learn.

## Estrutura do repositório

- `notebook/` – notebook do projeto (`.ipynb`)
- `relatorio/` – relatório completo em Markdown
- `apresentacao/` – slides finais
- `imagens/` – gráficos usados no relatório
