# Classificação de Caatinga Seca vs. Área Desmatada com Sentinel-2

Repositório do Trabalho Final da disciplina de **Inteligência Artificial** (Graduação em Computação — **UFC**).

## Sobre o Projeto

Durante o período de estiagem no semiárido nordestino, a vegetação nativa da Caatinga perde a folhagem (comportamento caducifólio) e apresenta coloração acinzentada/amarronzada no espectro visível, o que dificulta a diferenciação visual entre **vegetação nativa seca preservada** e **áreas efetivamente desmatadas / solo exposto**.

Este projeto constrói uma base de dados própria a partir de imagens multiespectrais **Sentinel-2 Level-2A (10 m/pixel)** de cinco municípios cearenses em 2025 para treinar e avaliar Redes Neurais Convolucionais (CNNs) na classificação binária entre `caatinga_seca` e `area_desmatada`.

### Originalidade do Dataset

Antes da definição do tema, foi realizada uma verificação nos principais repositórios públicos (**Kaggle, Hugging Face, UCI, Zenodo, Roboflow e GitHub**). Não foi encontrada base pronta equivalente de recortes Sentinel-2 voltada especificamente para diferenciar Caatinga seca preservada de áreas desmatadas/solo exposto:
- Produtos públicos do bioma como **MapBiomas** e **PRODES Caatinga** disponibilizam mapas cartográficos anuais e vetores de alerta, não datasets de patches rotulados para classificação binária por CNN;
- Benchmarks orbitais conhecidos (**EuroSAT**, **BigEarthNet**, bases da Amazônia/Cerrado) pertencem a outros biomas e regimes climáticos, sem a fenologia caducifólia típica da Caatinga na seca.

As imagens brutas do Sentinel-2 atuam apenas como o sensor aberto; toda a seleção espaço-temporal, filtragem física, amostragem, rotulagem e divisão espacial foram construídas pela equipe.

![Exemplos das classes em RGB seco, Falsa-Cor SWIR e RGB chuvoso](dataset/figuras/02_exemplos_classes_rgb_swir_chuva.png)

---

## Resumo do Dataset

- **Total de amostras:** `1.174` recortes de `32×32 pixels` (`320 m × 320 m` = `10,24 ha` por imagem), sem sobreposição espacial (passo mínimo de `480 m`).
- **Bandas espectrais (estação seca — out/nov de 2025):** `B02` (Blue), `B03` (Green), `B04` (Red), `B08` (NIR), `B11` (SWIR1) e `B12` (SWIR2), acompanhadas de cena da estação chuvosa (mar/mai de 2025) usada para verificação durante a rotulagem.
- **Divisão espacial por município (sem vazamento entre treino, validação e teste):**

| Split | Municípios | `caatinga_seca` (0) | `area_desmatada` (1) | Total |
|---|---|---:|---:|---:|
| `train` | Quixadá, Tauá, Irauçuba | 411 | 267 | **678** |
| `val` | Jaguaribe | 115 | 138 | **253** |
| `test` | Campos Sales | 116 | 127 | **243** |
| **Total** | **5 municípios (CE)** | **642** | **532** | **1.174** |

Distância mínima entre amostras de treino e teste: **82,43 km**.  
Detalhes completos de coleta, filtros físicos (`SCL`, `NDVI`, correção de baseline) e limitações estão documentados em [`dataset/DATASHEET.md`](dataset/DATASHEET.md).

![Distribuição do dataset por município e classe](dataset/figuras/01_distribuicao_dataset.png)

---

## Modelo de Classificação

Uma CNN pequena (3 blocos convolucionais, cerca de 95 mil parâmetros) recebe o recorte 32×32 com as 6 bandas da estação seca e classifica entre `caatinga_seca` e `area_desmatada`. O treino leva poucos segundos na GPU.

| Modelo | Validação (Jaguaribe) | Teste (Campos Sales) |
|---|---:|---:|
| Limiar de NDVI | 89,7% | 87,7% |
| Regressão logística (médias das 6 bandas) | 96,0% | 100% |
| **CNN (6 bandas, 32×32)** | **99,2%** | **99,2%** |

Como rodar, como o modelo funciona e como interpretar os resultados (inclusive por que um baseline espectral simples também vai bem) estão em [`modelo/README.md`](modelo/README.md).

![Matriz de confusão no teste](modelo/figuras/04_matriz_confusao_teste.png)

---

## Estrutura do Repositório

```text
.
├── coleta/
│   └── 01_Coleta_Sentinel2_e_PDFs_Rotulagem.ipynb   # Extração via Planetary Computer STAC e geração das pranchas
├── modelo/
│   ├── 02_Classificacao_CNN.ipynb                   # Treino e avaliação da CNN + comparação com baselines
│   ├── README.md                                    # Como rodar e como o modelo funciona
│   ├── requirements.txt                             # Dependências para rodar localmente
│   └── figuras/                                     # Curvas de treino, matriz de confusão e exemplos
└── dataset/
    ├── DATASHEET.md                                 # Documentação técnica completa da base de dados
    ├── metadata_dataset.csv                         # Coordenadas, datas, índices espectrais, classe e split
    ├── resumo_cenas_coletadas.csv                   # Registro das cenas Sentinel-2 L2A de 2025 por município
    ├── dataset_caatinga_s2.npz                      # Tensores float32 com as 6 bandas L2A (N, 6, 32, 32)
    ├── figuras/                                     # Gráficos de distribuição e exemplos das classes
    ├── imagens_png/                                 # PNGs RGB (B04-B03-B02) separados em train/val/test
    └── imagens_swir_png/                            # PNGs Falsa-Cor SWIR (B11-B08-B04) em train/val/test
```

---

## Como Carregar o Dataset

### Opção 1 — Carregando as pastas PNG (`ImageFolder` no PyTorch ou Keras)
Útil para modelos de 3 canais em cor natural (`dataset/imagens_png`) ou falsa-cor SWIR (`dataset/imagens_swir_png`):

```python
from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

train_ds = datasets.ImageFolder("dataset/imagens_swir_png/train", transform=transform)
val_ds   = datasets.ImageFolder("dataset/imagens_swir_png/val", transform=transform)
test_ds  = datasets.ImageFolder("dataset/imagens_swir_png/test", transform=transform)
```

### Opção 2 — Carregando o tensor multiespectral de 6 bandas (`.npz`)
Recomendado para experimentos customizados com reflectância de superfície em `float32` (`[B02, B03, B04, B08, B11, B12]`):

```python
import numpy as np

data = np.load("dataset/dataset_caatinga_s2.npz", allow_pickle=True)
X_dry  = data["X_dry"]    # (1174, 6, 32, 32) -> [B02, B03, B04, B08, B11, B12]
y      = data["y"]        # (1174,) -> 0: caatinga_seca, 1: area_desmatada
splits = data["splits"]   # 'train', 'val' ou 'test'

X_train, y_train = X_dry[splits == "train"], y[splits == "train"]
X_val,   y_val   = X_dry[splits == "val"],   y[splits == "val"]
X_test,  y_test  = X_dry[splits == "test"],  y[splits == "test"]
```

---

## Equipe e Entrega

- **Curso / Instituição:** Graduação em Computação — Universidade Federal do Ceará (UFC)
- **Disciplina:** Inteligência Artificial (2026.2)
- **Integrantes:**
- FRANCISCO DAVID VAZ DE SOUSA
- GABRIEL HENRIQUE MONTEIRO DE MORAIS
- LUCAS SANTOS MAIA
- RUAN DAVID FREITAS DE OLIVEIRA 
- **Vídeo de apresentação:** *(link a adicionar)*

*Dados brutos: contém dados Copernicus Sentinel modificados (2025), acessados via Microsoft Planetary Computer.*
