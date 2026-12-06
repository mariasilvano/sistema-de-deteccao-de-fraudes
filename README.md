# Sistema de detecção de fraudes

Projeto 3 da Trilha de Dados e IA do Banco Elas, Equipe 9. Neste projeto treinamos um modelo em Python para reconhecer transações suspeitas nos dados da nossa equipe. O trabalho segue as 5 partes do enunciado, mais o bônus.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mariasilvano/sistema-de-deteccao-de-fraudes/blob/main/ml/Sistema__de_deteccao_de_fraudes.ipynb)

## Dados

`ml/transacoes_equipe_08.csv` tem 1.298 transações simuladas, de maio a outubro de 2026. Cada linha traz o valor, o saldo antes da operação, o tipo e a modalidade, dados da conta de destino e a coluna `suspeita`, que vale 1 quando a fraude foi confirmada.

## Parte 1: limpeza

Encontramos cinco tipos de sujeira na base. Para cada um, registramos no notebook o que achamos, o que decidimos fazer e por quê.

| Problema | Decisão | Motivo |
|---|---|---|
| 6 linhas duplicadas | Apagar as cópias | Registros repetidos distorcem as contagens e a taxa de fraude |
| `transferencia` escrita de 4 jeitos (24 linhas) | Padronizar em minúsculas e sem acento | Apagar jogaria fora transações válidas, e o `get_dummies` criaria uma coluna para cada grafia |
| 9 linhas sem `categoria` | Preencher com `desconhecida` | O resto da linha é bom, e `outros` afirmaria uma categoria que não conhecemos |
| 9 linhas sem `valor` | Apagar | Não dá para inventar o valor de uma movimentação, e nenhuma dessas linhas é fraude |
| 2 idades de 212 anos | Trocar pela idade da mesma conta nas outras transações (33 e 28 anos) | É erro de cadastro, e a própria conta mostra a idade real da titular |
| 2 contagens de `-1` em `transacoes_24h` | Trocar pela mediana das contagens válidas | Uma conta não faz um número negativo de operações |

Os campos de conta de destino ficam vazios em saques e depósitos. Isso é esperado, então mantivemos essas linhas e preenchemos `idade_conta_destino_dias` com `-1`, que significa "não se aplica". Preencher com 0 faria parecer uma conta criada hoje.

Juntamos todos os tratamentos na função `limpar(df)`. A base foi de 1.298 para 1.283 linhas.

## Parte 2: investigação do golpe

A taxa geral de fraude é de 4,05% (52 transações). Com `groupby`, procuramos os grupos em que essa taxa dispara.

| Grupo | Taxa de fraude |
|---|---|
| Saques e depósitos | 0% |
| Transferências | 6,4% |
| Destino já usado pela cliente | 0,4% |
| Destino novo | 24% |
| Conta de destino com mais de 1 ano | 1,2% |
| Conta de destino com até 29 dias | 100% (12 de 12) |

O valor da transferência também separa bem os dois grupos. Só 61 das 813 transferências passam de R$ 1.000, e elas concentram 39 das 52 fraudes.

```mermaid
xychart-beta
    title "Taxa de fraude por faixa de valor da transferência (%)"
    x-axis ["Até R$ 300", "R$ 300 a 1.000", "R$ 1.000 a 2.500", "R$ 2.500 a 6.000"]
    y-axis "Fraudes (%)" 0 --> 100
    bar [0.9, 4.0, 50.0, 84.0]
```

Seguindo a dica do enunciado, criamos uma coluna que marca os valores múltiplos de R$ 500:

```python
df["valor_redondo"] = (df["valor"] % 500 == 0).astype(int)
```

Transações de valor redondo têm 69% de fraude, contra 1,3% nas de valor quebrado. Quando o valor é redondo e o destino é novo, a taxa chega a 92% (36 de 39).

```mermaid
pie showData
    title As 52 fraudes da base
    "Valor redondo para destino novo" : 36
    "Valor quebrado para conta de até 5 dias" : 12
    "Outras" : 4
```

O golpe principal são transferências de valor redondo, entre R$ 1.000 e R$ 5.000, para contas que a cliente nunca tinha usado e que foram criadas há até cerca de 1 ano. Achamos também um segundo padrão, com 12 fraudes: valor quebrado para contas criadas há no máximo 5 dias.

## Parte 3: primeiro modelo

Treinar um modelo é entregar exemplos já respondidos para o algoritmo descobrir as regras sozinho. As colunas da transação são as pistas (`X`) e `suspeita` é o gabarito (`y`). Depois de treinado, o modelo devolve para cada transação uma nota de 0 a 1, e notas a partir de 0,5 viram bloqueio.

Deixamos de fora os identificadores e a data, transformamos os textos em números com `get_dummies` e separamos 70% dos dados para treino (898 transações, 36 fraudes) e 30% para teste (385 transações, 16 fraudes).

Treinamos uma Árvore de Decisão (`max_depth=4`). Cada nó faz uma pergunta sobre uma coluna, e cada folha guarda a proporção de fraudes que caíram ali no treino. O diagrama resume a árvore que o notebook imprime com `export_text`, com os dois últimos níveis agrupados. A primeira pergunta que ela aprendeu é a coluna que criamos.

```mermaid
flowchart TD
    A{"Valor redondo?"} -- não --> B{"Destino novo?"}
    A -- sim --> C{"Valor acima de R$ 1.250?"}

    B -- sim --> E{"Conta de destino com mais de 18 dias?"}
    E -- não --> F["Bloqueia"]
    E -- sim --> G["Aprova"]

    B -- não --> D{"Categoria 'contas'?"}
    D -- não --> H["Aprova"]
    D -- sim --> I{"Conta de destino com mais de 2.878 dias?"}
    I -- não --> J["Aprova"]
    I -- sim --> K["Bloqueia"]

    C -- não --> L{"Conta de destino com mais de 339 dias?"}
    C -- sim --> M["Bloqueia"]
    L -- sim --> N["Aprova"]
    L -- não --> O{"Tipo conta corrente?"}
    O -- não --> P["Bloqueia"]
    O -- sim --> Q["Aprova"]
```

No teste, a árvore identificou 14 das 16 fraudes e bloqueou 1 transação legítima. Como régua, usamos um modelo que sempre responde "normal": ele acerta 96% das vezes e não pega nenhuma fraude. Por isso olhamos precisão e recall, e não a acurácia.

| Métrica | O que mede |
|---|---|
| Recall | Das fraudes reais, quantas o modelo pegou |
| Precisão | Dos bloqueios, quantos eram fraude de verdade |

## Parte 4: comparação e escolha do modelo

Com 52 fraudes, uma única divisão de teste pode enganar. Usamos validação cruzada estratificada: os dados são divididos em 5 partes, o modelo treina em 4 e é testado na que sobrou, 5 vezes, e o resultado é a média.

| Modelo | Precisão | Recall |
|---|---|---|
| Árvore de Decisão | 0,942 | 0,904 |
| Floresta Aleatória | 0,982 | 0,867 |
| Árvore sem `valor_redondo` | 0,876 | 0,824 |

Sem `valor_redondo`, o recall da Árvore cai de 0,904 para 0,824, ou seja, ela passa a deixar escapar cerca de 1 em cada 6 fraudes. Esse número mostra que a investigação da Parte 2 valeu a pena.

Escolhemos a Árvore como modelo oficial, pelo recall. No nosso golpe saem de R$ 1.000 a R$ 5.000 de uma vez, e esse dinheiro é difícil de recuperar. Bloquear uma cliente honesta é um incômodo: ela confirma a operação e segue. As regras da árvore também podem ser lidas, o que ajuda a explicar cada bloqueio.

## Parte 5: modelo em uso

Treinamos a Árvore de Decisão escolhida (`max_depth=4`) com todas as 1.283 transações limpas e salvamos o modelo em `ml/modelo_fraude.joblib`, junto com a lista de colunas usada no treino em `ml/colunas.joblib`.

A função `prever(transacao)` carrega os dois arquivos, recebe uma transação em um dicionário, repete as transformações do treino e devolve um dicionário com a decisão (`suspeita`, 1 para bloquear) e a probabilidade de fraude. As transformações são: criar `valor_redondo`, preencher `idade_conta_destino_dias` com `-1` quando não há conta de destino, aplicar `get_dummies` e alinhar as colunas com as do treino.

Testamos com quatro transações:

| Caso | Resultado | Probabilidade |
|---|---|---|
| Pix de R$ 3.000 (valor redondo) para conta de 45 dias | Bloqueada | 1,0 |
| Pix de R$ 482,74 para conta criada há 2 dias | Bloqueada | 1,0 |
| Pix de R$ 172,92 de mercado para conta de 495 dias | Aprovada | 0,0 |
| Saque de R$ 150, sem conta de destino | Aprovada | 0,0308 |

Os dois primeiros casos seguem os dois padrões de golpe encontrados na Parte 2. O quarto caso confirma que uma transação sem conta de destino, como um saque, passa pela função sem erro e é tratada como "não se aplica".

## Bônus

Para o bônus, estudamos como a Floresta funciona por dentro e testamos dois modelos novos.

### Como funcionam os outros modelos

A Floresta Aleatória treina 100 árvores. Cada uma recebe uma amostra sorteada das linhas e, a cada pergunta, só pode escolher entre algumas colunas sorteadas, então as árvores aprendem regras diferentes. Todas avaliam a mesma transação, e a nota é a fração que votou em fraude. O exemplo abaixo usa três árvores para caber no desenho.

```mermaid
flowchart TD
    T["Pix de R$ 2.058,90 para conta criada há 200 dias"] --> A1["Árvore 1: normal"]
    T --> A2["Árvore 2: fraude"]
    T --> A3["Árvore 3: normal"]
    A1 --> N["Nota: 1 voto em 3 = 0,33"]
    A2 --> N
    A3 --> N
    N --> D["Abaixo de 0,5: aprova"]
```

A versão balanceada (`class_weight="balanced"`) é a mesma floresta com uma regra a mais no treino. Como há 1.231 transações normais para 52 fraudes, errar uma fraude passa a pesar cerca de 24 vezes mais.

A Regressão Logística não faz perguntas. Cada coluna recebe um peso, o modelo soma os pontos da transação e converte a soma em uma nota de 0 a 1. O `StandardScaler` coloca as colunas na mesma escala antes, porque `valor` chega a milhares e as outras valem 0 ou 1.

```mermaid
flowchart LR
    V["Valor alto: +0,93"] --> S["Soma dos pontos"]
    C["Valor redondo: +0,53"] --> S
    B["Saldo alto: -1,07"] --> S
    S --> N["Nota de 0 a 1"]
```

### Mais modelos

Rodamos os dois modelos novos na mesma validação cruzada da Parte 4.

| Modelo | Precisão | Recall |
|---|---|---|
| Árvore de Decisão | 0,942 | 0,904 |
| Floresta Aleatória | 0,982 | 0,867 |
| Floresta Aleatória balanceada | 0,924 | 0,847 |
| Regressão Logística com escala | 0,871 | 0,655 |

```mermaid
xychart-beta
    title "Recall na validação cruzada"
    x-axis ["Árvore", "Floresta", "Floresta balanceada", "Regressão logística"]
    y-axis "Recall" 0 --> 1
    bar [0.904, 0.867, 0.847, 0.655]
```

Nenhum supera o recall da Árvore. Nossa explicação para o pior resultado da Regressão Logística é que ela trata cada coluna por conta própria, e o nosso golpe é uma combinação de pistas (valor redondo, destino novo e faixa de valor). Árvores representam esse tipo de combinação com perguntas encadeadas.

### Limiar de decisão

O limiar é a nota de corte para bloquear. Baixar o limiar deixa o banco mais rigoroso: passam menos fraudes e mais clientes honestas são bloqueadas.

| Limiar | Árvore: fraudes que passaram | Árvore: alarmes falsos | Floresta: fraudes que passaram | Floresta: alarmes falsos |
|---|---|---|---|---|
| 0,5 | 5 | 3 | 7 | 1 |
| 0,3 | 5 | 3 | 4 | 7 |
| 0,1 | 5 | 3 | 4 | 33 |

Na Árvore, baixar o limiar não muda o resultado: nos três limiares passam 5 fraudes e ocorrem 3 alarmes falsos. Ela tem poucas folhas e cada folha dá uma nota fixa, então quase nenhuma transação fica com nota entre 0,1 e 0,5. Na Floresta a nota é uma média de 100 votos e muda aos poucos, por isso o limiar faz diferença. Mantivemos a Árvore com limiar 0,5. A Floresta com 0,3 pega uma fraude a mais e gera quatro alarmes falsos a mais, uma diferença pequena para abrir mão de regras que podem ser lidas.

## Como executar

Abra `Sistema__de_deteccao_de_fraudes.ipynb` no Google Colab e use Ambiente de execução > Reiniciar e executar tudo. O notebook lê o CSV direto deste repositório.

## Limitações e próximos passos

A base tem 52 fraudes, então os números variam de uma divisão para outra, e o modelo conhece apenas o golpe desta base. Próximo passo: combinar `idade_conta_destino_dias` com o horário da transação, extraído de `data_hora`.

## Equipe

Anna Karolina, Graciane, Julia Maria, Maria Beatriz, Maria Gabriela e Sofia Mayumi.
