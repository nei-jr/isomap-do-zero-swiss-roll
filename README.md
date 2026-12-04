# Isomap do zero: desenrolando o Swiss roll com grafos e autovalores

Os dados estão em 3D, mas na verdade são uma folha 2D enrolada. Só olhando as coordenadas dos pontos, sem saber como a folha foi enrolada, dá para desenrolá-la?

Neste notebook implemento o Isomap em PyTorch, sem usar `sklearn.manifold.Isomap`, e testo no Swiss roll (1000 pontos, com ruído). O gerador do scikit-learn devolve a posição de cada ponto na folha aberta, então dá para medir quanto o método acerta em vez de só olhar o gráfico.

![PCA, Isomap e a folha verdadeira](img/pca_isomap_folha.png)

A cor é a posição ao longo do rolo. O PCA só consegue achatar o rolo, e as camadas caem umas sobre as outras. O Isomap desenrola: as cores saem em ordem, como na folha verdadeira.

## A ideia

Isomap = MDS clássico aplicado a distâncias **geodésicas**, ou seja, medidas andando sobre a superfície e não em linha reta pelo ar.

Dois pontos em voltas vizinhas do rolo estão a 4,9 unidades em linha reta, mas a 61,5 andando sobre a folha. Nenhum método que só enxerga a distância euclidiana consegue separar esses dois pontos.

Para estimar a geodésica sem conhecer a superfície:

1. **Grafo de k vizinhos.** Localmente a superfície parece plana, então entre vizinhos próximos a distância euclidiana é uma boa aproximação. Ligo cada ponto aos seus k vizinhos e simetrizo o grafo.
2. **Caminhos mínimos.** A distância entre pontos distantes vira o caminho mais curto pelo grafo, uma soma de passos curtos que acompanha a superfície. Implementei o Floyd–Warshall vetorizado (um único laço, com broadcasting) e conferi com o Dijkstra do SciPy: a diferença é de $10^{-13}$.
3. **MDS clássico** nessa matriz de distâncias: $B = -\tfrac12 H D^{(2)} H$ e $Y = V_2\Lambda_2^{1/2}$. É a mesma função do [projeto do MDS](https://github.com/nei-jr/mds-do-zero-cidades); só muda a distância que entra.

## Resultados

| | PCA | Isomap (k = 10) |
|---|---|---|
| Ordem ao longo do rolo (Spearman $\lvert\rho(y_1, t)\rvert$) | 0,196 | **1,000** |
| Altura (Spearman $\lvert\rho(y_2, h)\rvert$) | 0,700 | **0,994** |

- Depois de alinhar com a folha verdadeira (Procrustes), o erro médio de posição é 1,3 unidade numa folha de 89 × 22.
- O resultado bate com o `sklearn.manifold.Isomap` até $10^{-12}$.
- O caminho no grafo fica um pouco acima da geodésica verdadeira, porque anda em zigue-zague entre vizinhos em vez de seguir a reta da folha aberta.

![Caminho no grafo contra a geodésica verdadeira](img/grafo_vs_geodesica.png)

## O que os autovalores contam

| | $\lambda_2/\lambda_1$ | $\lambda_3/\lambda_1$ |
|---|---|---|
| PCA | 0,809 | 0,723 |
| Isomap | 0,058 | 0,008 |

Para o PCA, o rolo é um objeto 3D: os três autovalores têm tamanho parecido. No Isomap, dois se destacam e o resto despenca. Ele descobre sozinho que a dimensão intrínseca é 2.

A razão $\lambda_2/\lambda_1$ também tem explicação. Os autovalores são proporcionais às variâncias das coordenadas, e uma variável uniforme num intervalo de tamanho $L$ tem variância $L^2/12$. Então $\lambda_2/\lambda_1 \approx (\text{altura}/\text{comprimento})^2 = (22/89)^2 = 0{,}062$, bem perto do 0,058 medido.

![Espectro do PCA e do Isomap](img/espectro_pca_isomap.png)

## A parte que eu achei mais interessante: uma aresta basta para estragar tudo

O único hiperparâmetro do Isomap é k, e ele é delicado:

- **k pequeno demais:** o grafo fica desconectado e há pares de pontos sem caminho entre eles.
- **k grande demais:** aparecem arestas que atravessam o ar entre camadas do rolo, os "curtos-circuitos".

Como o Swiss roll tem gabarito, dá para contar exatamente quantas arestas pulam de camada:

| k | Arestas de atalho | Spearman $\lvert\rho(y_1, t)\rvert$ |
|---|---|---|
| 3 | 0 | grafo desconectado |
| 5 | 0 | 0,999 |
| 10 | 0 | 1,000 |
| 15 | **1** | **0,759** |
| 20 | 31 | 0,005 |
| 50 | 2579 | 0,176 |

![Efeito de k no resultado do Isomap](img/efeito_de_k.png)

Com k = 15, uma única aresta errada derruba a correlação de 1,000 para 0,759. O caminho mínimo sempre escolhe o atalho, então todos os caminhos que passam perto dele são desviados. Com k = 20 são 31 atalhos, e o resultado deixa de ter relação com a folha:

![Arestas de curto-circuito com k = 20](img/atalhos_k20.png)

Essa é a principal fraqueza do método: ele é sensível a ruído e à escolha de k.

## Isomap e t-SNE

![PCA, Isomap e t-SNE](img/pca_isomap_tsne.png)

| | PCA | Isomap | t-SNE |
|---|---|---|---|
| O que preserva | variância (distâncias euclidianas) | distâncias geodésicas | vizinhanças locais |
| Solução | fechada (SVD) | fechada (autovalores) | iterativa, depende da semente |
| Desenrola o rolo? | não | sim | localmente, mas pode rasgar a folha |
| Distâncias grandes no gráfico têm significado? | sim | sim | não |
| Custo | $O(ND^2)$ | $O(N^3)$ | $O(N^2)$ ou $O(N \log N)$ aproximado |

## Limitações e próximos passos

- **Escala:** a matriz $N \times N$ e o custo $O(N^3)$ tornam o método inviável para centenas de milhares de pontos. As saídas usuais são o Landmark Isomap e o Dijkstra em grafo esparso.
- **Escolha de k:** um próximo experimento seria escolher k automaticamente, por exemplo pelo menor k que deixa o grafo conectado ou pela estabilidade do espectro.
- **Outros métodos:** comparar LLE, Laplacian Eigenmaps e UMAP no mesmo gabarito.

## Como rodar

```bash
pip install torch numpy scipy scikit-learn matplotlib jupyter
jupyter notebook isomap.ipynb
```

Testado com Python 3.13. Tudo roda em CPU; o Floyd–Warshall com 1000 pontos leva menos de um segundo.

## Referência

Murphy, K. P. *Probabilistic Machine Learning: An Introduction*. MIT Press, 2022. Seção 20.4.5 (Isomap).
