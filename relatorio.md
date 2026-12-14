# Projeto Final – Análise de Dataset e Aplicação de Modelo de Machine Learning

## 1. Integrantes

- Rafael Leite Firmino – RA: 1493073
- Guilherme de Oliveira Ferreira – RA: XXXXXXXX

## 2. Dataset utilizado

- **Nome:** Wine Dataset
- **Link:** https://archive.ics.uci.edu/dataset/109/wine (também disponível em `sklearn.datasets.load_wine`)
- **Contexto do problema:** o dataset reúne análises químicas de vinhos produzidos na mesma região da Itália, mas feitos com três tipos (cultivares) diferentes de uva. O problema é descobrir, a partir da composição química, de qual cultivar o vinho veio.
- **Quantidade de registros:** 178
- **Quantidade de atributos:** 13 (todos numéricos)
- **Variável-alvo (target):** `target`, a classe do vinho (0, 1 ou 2)
- **Tipo do problema:** classificação (3 classes)

### Principais variáveis

| Variável | Descrição |
|---|---|
| alcohol | teor alcoólico |
| malic_acid | ácido málico |
| ash | cinzas |
| alcalinity_of_ash | alcalinidade das cinzas |
| magnesium | magnésio |
| total_phenols | fenóis totais |
| flavanoids | flavonoides |
| nonflavanoid_phenols | fenóis não flavonoides |
| proanthocyanins | proantocianinas |
| color_intensity | intensidade da cor |
| hue | matiz |
| od280/od315_of_diluted_wines | OD280/OD315 de vinhos diluídos (medida de absorção de luz) |
| proline | prolina |

## 3. Análise estatística do dataset

| Atributo | Média | Mediana | Mínimo | Máximo | Desvio padrão |
|---|---|---|---|---|---|
| alcohol | 13,00 | 13,05 | 11,03 | 14,83 | 0,81 |
| malic_acid | 2,34 | 1,87 | 0,74 | 5,80 | 1,12 |
| ash | 2,37 | 2,36 | 1,36 | 3,23 | 0,27 |
| alcalinity_of_ash | 19,49 | 19,50 | 10,60 | 30,00 | 3,34 |
| magnesium | 99,74 | 98,00 | 70,00 | 162,00 | 14,28 |
| total_phenols | 2,30 | 2,36 | 0,98 | 3,88 | 0,63 |
| flavanoids | 2,03 | 2,13 | 0,34 | 5,08 | 1,00 |
| nonflavanoid_phenols | 0,36 | 0,34 | 0,13 | 0,66 | 0,12 |
| proanthocyanins | 1,59 | 1,56 | 0,41 | 3,58 | 0,57 |
| color_intensity | 5,06 | 4,69 | 1,28 | 13,00 | 2,32 |
| hue | 0,96 | 0,96 | 0,48 | 1,71 | 0,23 |
| od280/od315_of_diluted_wines | 2,61 | 2,78 | 1,27 | 4,00 | 0,71 |
| proline | 746,89 | 673,50 | 278,00 | 1680,00 | 314,91 |

### Distribuição da variável-alvo

| Classe | Quantidade |
|---|---|
| 0 (class_0) | 59 |
| 1 (class_1) | 71 |
| 2 (class_2) | 48 |

![Distribuição do target](../imagens/distribuicao_target.png)

### Principais observações

- As classes estão levemente desbalanceadas (a classe 1 tem 71 vinhos e a classe 2 tem 48), mas nada que prejudique a análise.
- **As escalas dos atributos são muito diferentes.** A prolina vai de 278 a 1680 (desvio padrão de 314,91), enquanto o matiz (*hue*) vai de 0,48 a 1,71 (desvio padrão de 0,23). Isso é importante para modelos baseados em distância, como o KNN.
- Em alguns atributos a média é maior que a mediana (por exemplo *malic_acid*, 2,34 contra 1,87, e *proline*, 746,89 contra 673,50), o que sugere valores altos puxando a média para cima.
- O dataset é pequeno (178 registros), então os resultados de teste são sensíveis a poucos erros.

## 4. Modelo de Machine Learning

- **Nome:** KNN (K-Nearest Neighbors, K vizinhos mais próximos)
- **Objetivo:** classificar um vinho novo em uma das três classes a partir dos 13 atributos químicos.
- **Como funciona:** o KNN não "aprende" uma fórmula. Ele guarda os dados de treino. Para classificar um vinho novo, calcula a distância dele até todos os vinhos conhecidos, seleciona os K mais próximos e escolhe a classe que mais aparece entre eles. É como perguntar a opinião dos K vizinhos mais parecidos e seguir a maioria.
- **Por que é adequado:** os atributos são todos numéricos, o dataset é pequeno (o KNN é lento só em bases grandes) e vinhos da mesma cultivar tendem a ter composição química parecida, ou seja, ficam próximos uns dos outros. Além disso, é fácil de explicar e de experimentar (basta mudar o K).

## 5. Execução inicial do modelo

- **Notebook no Google Colab:** COLE_O_LINK_AQUI

### Etapas executadas

1. Carregamento do dataset com `load_wine`.
2. Análise estatística (seção 3).
3. Divisão em treino (70%) e teste (30%), com `random_state=42` e `stratify=y` (para manter a proporção das classes).
4. **Treinamento:** `KNeighborsClassifier(n_neighbors=5)`, `fit` nos dados de treino, sem padronização.
5. **Teste:** `predict` nos 54 vinhos de teste.
6. Cálculo das métricas (média *macro*, que trata as três classes com o mesmo peso).

### Resultado da execução inicial (K=5, teste de 30%, sem padronização)

| Acurácia | Precisão | Recall | F1 |
|---|---|---|---|
| 0,722 | 0,722 | 0,719 | 0,717 |

## 6. Experimentos com novos parâmetros

Todos os experimentos usam a mesma divisão aleatória (`random_state=42`), exceto o Experimento 3, onde a proporção de teste muda justamente por ser o parâmetro testado.

### Experimento 1: aumentar o valor de K

- **Hipótese:** com mais vizinhos votando, o modelo fica mais estável, mas pode perder detalhes.
- **Parâmetro alterado:** K (`n_neighbors`).
- **Configuração inicial:** K = 5.
- **Nova configuração:** K = 15.
- **Métricas obtidas:** acurácia 0,722, precisão 0,750, recall 0,729, F1 0,725.
- **Comparação com a inicial:** a acurácia ficou idêntica (0,722). Precisão, recall e F1 subiram menos de 3 pontos percentuais.
- **Conclusão:** hipótese parcialmente confirmada. Mudar o K quase não alterou o resultado, o que indica que o problema do modelo inicial não estava no número de vizinhos.

### Experimento 2: padronizar os dados

- **Hipótese:** o KNN usa distância, então atributos com valores grandes (como a prolina) dominam os demais. Padronizar os dados deve melhorar bastante o desempenho.
- **Parâmetro alterado:** pré-processamento (inclusão do `StandardScaler`, que deixa cada atributo com média 0 e desvio padrão 1).
- **Configuração inicial:** dados originais, K = 5.
- **Nova configuração:** dados padronizados, K = 5.
- **Métricas obtidas:** acurácia 0,944, precisão 0,944, recall 0,952, F1 0,944.
- **Comparação com a inicial:** ganho de aproximadamente 22 pontos percentuais em todas as métricas.
- **Conclusão:** hipótese confirmada. Foi a mudança de maior impacto. Sem padronização, a distância era calculada quase só pela prolina; com ela, todos os 13 atributos passam a contribuir.

### Experimento 3: alterar a proporção treino/teste

- **Hipótese:** mudar a proporção entre treino e teste altera as métricas.
- **Parâmetro alterado:** `test_size`.
- **Configuração inicial:** 30% de teste (54 vinhos).
- **Nova configuração:** 20% de teste (36 vinhos).
- **Métricas obtidas:** acurácia 0,806, precisão 0,802, recall 0,805, F1 0,802.
- **Comparação com a inicial:** as métricas subiram cerca de 8 pontos percentuais.
- **Conclusão:** hipótese confirmada (as métricas mudaram), mas **não dá para dizer que 20% é melhor que 30%**. Os conjuntos de teste são diferentes e o de 20% é pequeno: cada erro vale quase 3 pontos de acurácia. A variação pode ser efeito do acaso na divisão dos dados, e não do modelo.

## 7. Métricas e resultados

### Tabela comparativa

| Execução | K | Teste | Padronizado | Acurácia | Precisão | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Inicial | 5 | 30% | Não | 0,722 | 0,722 | 0,719 | 0,717 |
| Exp 1 | 15 | 30% | Não | 0,722 | 0,750 | 0,729 | 0,725 |
| Exp 2 | 5 | 30% | **Sim** | **0,944** | **0,944** | **0,952** | **0,944** |
| Exp 3 | 5 | 20% | Não | 0,806 | 0,802 | 0,805 | 0,802 |

### Matrizes de confusão

Linhas = classe real; colunas = classe prevista.

**Execução inicial (54 vinhos de teste):**

| Real \ Previsto | class_0 | class_1 | class_2 |
|---|---|---|---|
| class_0 | 16 | 0 | 2 |
| class_1 | 0 | 14 | 7 |
| class_2 | 2 | 4 | 9 |

**Experimento 2, com dados padronizados (54 vinhos de teste):**

| Real \ Previsto | class_0 | class_1 | class_2 |
|---|---|---|---|
| class_0 | 18 | 0 | 0 |
| class_1 | 0 | 18 | 3 |
| class_2 | 0 | 0 | 15 |

![Matriz de confusão inicial](../imagens/matriz_inicial.png)
![Matriz de confusão com padronização](../imagens/matriz_padronizado.png)

### Atributos mais relevantes

Correlação (em valor absoluto) de cada atributo com a classe do vinho:

| Atributo | Correlação |
|---|---|
| flavanoids | 0,847 |
| od280/od315_of_diluted_wines | 0,788 |
| total_phenols | 0,719 |
| proline | 0,634 |
| hue | 0,617 |
| alcalinity_of_ash | 0,518 |
| proanthocyanins | 0,499 |
| nonflavanoid_phenols | 0,489 |
| malic_acid | 0,438 |
| alcohol | 0,328 |
| color_intensity | 0,266 |
| magnesium | 0,209 |
| ash | 0,050 |

## 8. Interpretação dos resultados

**O que foi possível aprender sobre o dataset.** Os vinhos das três cultivares têm composições químicas diferentes o bastante para que um modelo simples consiga separá-los com mais de 94% de acerto. Também aprendemos que os atributos estão em escalas muito diferentes, o que afeta diretamente alguns modelos.

**Atributos mais relevantes.** Pela correlação com a classe, os mais relevantes parecem ser *flavanoids* (0,847), *od280/od315* (0,788) e *total_phenols* (0,719). O atributo *ash* (0,050) quase não tem relação com a classe. Vale ressaltar que a correlação trata a classe como um número (0, 1, 2), então é uma indicação aproximada e não uma medida exata de importância.

**Os resultados foram satisfatórios?** O resultado inicial (72,2% de acurácia) foi fraco para um dataset considerado fácil. Após padronizar os dados, o modelo chegou a 94,4% de acurácia e F1 de 0,944, o que é um resultado muito bom.

**O que melhorou ou piorou o desempenho.**
- A **padronização** foi a alteração que mais melhorou o modelo (+22 pontos percentuais).
- Aumentar o **K** para 15 praticamente não mudou nada.
- Reduzir o conjunto de **teste** para 20% alterou as métricas, mas por efeito da amostra menor e diferente, não por uma melhora real do modelo.
- Nenhuma alteração testada piorou o desempenho.

**O que mostram as matrizes de confusão.** No modelo inicial, o maior problema foi a classe 1: 7 dos 21 vinhos dessa classe foram previstos como classe 2, e 4 vinhos da classe 2 foram previstos como classe 1. A classe 0 foi a mais bem reconhecida (16 de 18 acertos). Com a padronização, restaram apenas 3 erros, todos de vinhos da classe 1 previstos como classe 2; as classes 0 e 2 foram classificadas sem nenhum erro.

**Limitações observadas.**
- Dataset pequeno (178 registros): com apenas 54 ou 36 vinhos no teste, cada erro altera bastante as métricas.
- Foi usada uma única divisão treino/teste (`random_state=42`). Outra divisão poderia dar números diferentes. Uma validação cruzada daria um resultado mais confiável.
- Testamos poucos valores de K e não combinamos alterações (por exemplo, padronização com outros valores de K).

**O modelo é adequado ao problema?** Sim, desde que os dados sejam padronizados. O KNN com padronização teve ótimo desempenho, é simples de explicar e adequado a um dataset pequeno e totalmente numérico. Seria mais problemático em bases muito grandes, onde calcular distâncias para todos os registros fica lento.

## 9. Conclusão

O projeto mostrou que a **preparação dos dados pode importar mais do que os parâmetros do modelo**: ajustar o K quase não mudou o resultado, enquanto padronizar os atributos elevou a acurácia de 72,2% para 94,4%. Também aprendemos a cuidar da comparação entre experimentos, pois mudar o tamanho do teste muda o conjunto avaliado e torna a comparação direta enganosa.

## 10. Contribuições individuais

- **Rafael Leite Firmino:** PREENCHER
- **Guilherme de Oliveira Ferreira:** PREENCHER

## 11. Links

- Notebook (Colab): COLE_O_LINK_AQUI
- Vídeo: COLE_O_LINK_AQUI
