# Modelo de Classificação — CNN Caatinga Seca vs. Área Desmatada

Este documento explica o modelo de classificação do projeto: como rodar, como ele funciona e como ler os resultados.

Todo o código está no notebook [`02_Classificacao_CNN.ipynb`](02_Classificacao_CNN.ipynb), que já está salvo com as saídas da última execução.

---

## Como rodar

### Opção 1: Google Colab (recomendado)

1. Abra o notebook no Colab e ative a GPU em **Ambiente de execução → Alterar o tipo de ambiente → GPU T4**.
2. Deixe o dataset disponível em um destes caminhos (a célula 2 encontra o arquivo sozinha):
   - clonando o repositório: `!git clone https://github.com/Ruan-h/ia-caatinga-sentinel2.git` dentro de `/content`, ou
   - pelo Drive: `/content/drive/MyDrive/Trabalho_Final_IA_Caatinga/dataset/dataset_caatinga_s2.npz` (depois de montar o Drive).
3. Execute **Ambiente de execução → Executar tudo**.

O Colab já vem com todas as bibliotecas instaladas.

### Opção 2: Localmente

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r modelo/requirements.txt
jupyter notebook modelo/02_Classificacao_CNN.ipynb
```

Para treinar na GPU NVIDIA, instale o PyTorch com CUDA **antes** do `requirements.txt` (o comando exato para o seu sistema está em [pytorch.org/get-started](https://pytorch.org/get-started/locally/)), por exemplo:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Sem GPU o notebook roda normalmente na CPU. O modelo é pequeno: o treino leva **cerca de 3 s na GPU** (RTX 4060) e **cerca de 16 s na CPU**.

### O que é gerado

| Arquivo | Conteúdo |
|---|---|
| `modelo/cnn_caatinga_melhor.pt` | Pesos da melhor época (fica fora do git pelo `.gitignore`; é recriado a cada execução) |
| `modelo/figuras/03_curvas_treino.png` | Curvas de perda e acurácia (treino vs. validação) |
| `modelo/figuras/04_matriz_confusao_teste.png` | Matriz de confusão no conjunto de teste |
| `modelo/figuras/05_exemplos_predicoes_teste.png` | Previsões mais confiantes e casos mais difíceis do teste |

---

## Como funciona

### 1. Dados de entrada

Cada amostra é um recorte Sentinel-2 de **32×32 pixels** (320 m × 320 m) com as **6 bandas da estação seca**: `B02`, `B03`, `B04` (visível), `B08` (infravermelho próximo) e `B11`, `B12` (infravermelho de ondas curtas). Os dados vêm de `dataset/dataset_caatinga_s2.npz` (veja o [DATASHEET](../dataset/DATASHEET.md)).

A divisão já vem pronta no dataset e é **por município**, para o modelo nunca ser testado em uma região vizinha às que viu no treino:

| Conjunto | Município(s) | Amostras | Uso |
|---|---|---:|---|
| Treino | Quixadá, Tauá, Irauçuba | 678 | ajustar os pesos |
| Validação | Jaguaribe | 253 | escolher a melhor época |
| Teste | Campos Sales | 243 | avaliação final, usada uma única vez |

### 2. Pré-processamento

- **Normalização por banda:** cada banda é centrada e escalada com média e desvio padrão calculados **só no treino**. Isso evita que informação da validação ou do teste vaze para o modelo.
- **Aumento de dados:** a cada lote, as imagens são giradas (0°, 90°, 180° ou 270°) e espelhadas ao acaso. Uma imagem de satélite vista de cima não tem orientação certa, então isso cria variações válidas sem inventar dados.

### 3. Arquitetura

Uma CNN pequena de propósito, porque o treino tem só 678 recortes:

| Bloco | Camadas | Saída |
|---|---|---|
| Entrada | 6 bandas | 6 × 32 × 32 |
| Bloco 1 | Conv 3×3 → BatchNorm → ReLU → MaxPool | 32 × 16 × 16 |
| Bloco 2 | Conv 3×3 → BatchNorm → ReLU → MaxPool | 64 × 8 × 8 |
| Bloco 3 | Conv 3×3 → BatchNorm → ReLU → média global | 128 |
| Saída | Dropout 0,3 → Linear | 2 classes |

Total: **94.818 parâmetros**.

### 4. Treinamento

| Item | Valor |
|---|---|
| Otimizador | AdamW (`lr = 1e-3`, `weight_decay = 1e-3`) |
| Agenda da taxa de aprendizado | Cosseno ao longo de 60 épocas |
| Tamanho do lote | 64 |
| Função de perda | Entropia cruzada com **peso por classe** (o treino tem 411 de caatinga e 267 desmatados) |
| Escolha do modelo | Pesos da época com maior acurácia na **validação** |
| Semente | 42 (resultados podem variar levemente entre CPU e GPU) |

### 5. Avaliação

Depois do treino, o notebook carrega os pesos da melhor época e avalia **uma única vez** no teste. Ele também treina dois modelos de referência (*baselines*) para comparar:

- **Limiar de NDVI:** calcula o NDVI médio do recorte e classifica como desmatado o que fica abaixo de um limiar escolhido no treino.
- **Regressão logística nas médias das 6 bandas:** usa só a reflectância média de cada banda, sem olhar a forma ou a textura do recorte.

---

## Resultados (última execução, GPU RTX 4060)

| Modelo | Validação (Jaguaribe) | Teste (Campos Sales) |
|---|---:|---:|
| Limiar de NDVI | 89,7% | 87,7% |
| Regressão logística (médias das 6 bandas) | 96,0% | 100% |
| **CNN (6 bandas, 32×32)** | **99,2%** | **99,2%** |

No teste, a CNN errou 2 dos 243 recortes: duas áreas de `caatinga_seca` classificadas como `area_desmatada`. Na matriz de confusão isso aparece como recall de 98,3% para `caatinga_seca` e 100% para `area_desmatada`.

### Como interpretar

- **A CNN generaliza para um município novo:** a acurácia no teste (99,2%) fica igual à da validação, mesmo com o teste a mais de 82 km do treino.
- **O sinal é principalmente espectral:** a regressão logística, que só usa a média das bandas, também acerta todo o teste. Isso mostra que a diferença entre as classes está sobretudo na resposta no infravermelho (NIR/SWIR), e não na textura espacial. A CNN só leva vantagem clara na validação (99,2% contra 96,0%).
- **Por que o problema fica "fácil":** os rótulos vieram de triagem visual com critérios espectrais, e os recortes ambíguos (bordas 50/50, lajedos, água, área urbana) foram descartados. O teste mede o desempenho em **casos bem definidos**, não em um mapeamento contínuo de toda a paisagem.
- **Overfitting depois da época ~15:** a perda de validação começa a subir enquanto a de treino continua caindo (figura `03_curvas_treino.png`). Por isso o notebook guarda os pesos da melhor época na validação, em vez dos da última.
- **Casos mais difíceis:** recortes de Caatinga escura cortados por estradas ou manchas de solo claro, que ficam perto da fronteira entre as classes (figura `05_exemplos_predicoes_teste.png`).

---

## Estrutura do notebook

| Célula | O que faz |
|---|---|
| 1 | Imports, semente e escolha automática de GPU/CPU |
| 2 | Localiza o `dataset_caatinga_s2.npz` (repositório local, clone no Colab ou Google Drive) |
| 3 | Carrega e separa treino, validação e teste |
| 4 | Normalização por banda e `DataLoader`s |
| 5 | Definição da CNN |
| 6 | Treinamento com aumento de dados e escolha da melhor época |
| 7 | Curvas de aprendizado |
| 8 | Métricas e matriz de confusão no teste |
| 9 | Comparação com os baselines |
| 10 | Exemplos visuais de previsões |
