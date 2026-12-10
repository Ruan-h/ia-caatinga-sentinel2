# Datasheet — Caatinga Seca vs. Área Desmatada (Sentinel-2 L2A)

## 1. Objetivo
Conjunto de dados próprio construído para o Trabalho Final da disciplina de Inteligência Artificial (Graduação em Computação — UFC). O objetivo é fornecer recortes orbitais do satélite Sentinel-2 durante o período seco no semiárido cearense para classificação binária por Redes Neurais Convolucionais (CNN) entre duas classes:

- **`caatinga_seca` (label `0`):** vegetação nativa preservada da Caatinga (caducifólia/lenhosa) na estação seca.
- **`area_desmatada` (label `1`):** áreas com supressão visível da cobertura vegetal e solo exposto de origem antrópica.

Cada amostra corresponde a uma janela espacial de **32×32 pixels** na resolução de **10 m/pixel** (`320 m × 320 m`, equivalente a `10,24 hectares`). Verificou-se previamente em repositórios públicos (**Kaggle, Hugging Face, UCI, Zenodo, Roboflow e GitHub**) a inexistência de dataset pronto equivalente de patches Sentinel-2 para essa tarefa na Caatinga — produtos como MapBiomas e PRODES Caatinga são mapeamentos cartográficos/vetoriais anuais e benchmarks como EuroSAT/BigEarthNet cobrem outros biomas.

---

## 2. Fonte dos Dados e Cenas Utilizadas
As imagens brutas provêm do produto de reflectância de superfície **Sentinel-2 Level-2A** (programa Copernicus / ESA), acessadas por meio do catálogo STAC aberto do **Microsoft Planetary Computer** (`sentinel-2-l2a`). Para cada município foi selecionado um par de cenas sem cobertura significativa de nuvens no ano de **2025** — uma no auge da estação seca (entrada do modelo) e outra na estação chuvosa do mesmo ano (utilizada exclusivamente como referência auxiliar na etapa de rotulagem):

| Município | Código | Mesorregião | Cena Seca | Cena Chuvosa (Ref.) | Baseline |
|---|---|---|---|---|---|
| Quixadá | `QUI` | Sertão Central | `2025-10-16` | `2025-05-29` | `05.11` |
| Tauá | `TAU` | Sertão dos Inhamuns | `2025-10-06` | `2025-05-27` | `05.11` |
| Irauçuba | `IRA` | Noroeste Cearense | `2025-11-15` | `2025-04-17` | `05.11` |
| Jaguaribe | `JAG` | Médio Jaguaribe | `2025-10-26` | `2025-04-27` | `05.11` |
| Campos Sales | `CAM` | Cariri Oeste | `2025-10-04` | `2025-03-13` | `05.11` |

---

## 3. Coleta, Pré-processamento e Rotulagem

1. **Correção radiométrica e alinhamento espacial:**
   - Aplicação da correção de offset radiométrico do Processing Baseline `>= 04.00` (`reflectancia = clip((DN - 1000) / 10000, 0, 1)`).
   - Extração de 6 bandas na cena seca: Visível (`B02`, `B03`, `B04` a 10 m), Infravermelho Próximo (`B08` a 10 m) e Infravermelho de Ondas Curtas (`B11`, `B12` reamostradas de 20 m para 10 m por interpolação bilinear).
   - Alinhamento pixel a pixel entre cena seca e cena chuvosa na grade UTM de `30 km × 30 km` de cada município utilizando `WarpedVRT` (`rasterio`).

2. **Filtragem física e prevenção de sobreposição:**
   - Recorte em grade regular com passo (`stride`) de **48 pixels (`480 m` centro a centro)** para janelas de `32×32 px` (`320 m`), garantindo `160 m` livres entre recortes adjacentes (**zero sobreposição espacial**).
   - Uso da camada `SCL` (*Scene Classification Layer*) exigindo ao menos `95%` de pixels limpos nas classes de vegetação ou solo não vegetado (`SCL in {4, 5}`) na cena seca e ausência de nuvens/sombras densas na cena chuvosa.
   - Exclusão de lavouras irrigadas ativas na estação seca (`NDVI > 0.42` em mais de `20%` dos pixels do recorte).

3. **Estratégia de amostragem em duas etapas e triagem visual:**
   - **Etapa 1:** seleção de `200` candidatos por município (`1.000` no total) estratificados por tercis do índice `BSI` (*Bare Soil Index*).
   - **Etapa 2:** para corrigir o predomínio natural de vegetação nativa nos municípios mais preservados, extração complementar de `100` candidatos novos por município (`500` no total, excluindo coordenadas já amostradas) priorizando maior reflectância em `B04`/`B11`, menor `NDVI`/`NDTI` e filtro `B02 <= 0.14` para reduzir alvos urbanos de alta reflectância no azul.
   - **Rotulagem e validação:** os `1.500` candidatos foram organizados em pranchas contendo três painéis simultâneos (`Seca RGB B04-B03-B02`, `Seca Falsa-Cor SWIR B11-B08-B04` e `Chuvosa RGB`). O processo combinou **pré-avaliação assistida** sobre as pranchas com **validação visual humana conduzida pela equipe**, seguindo critérios espectrais e fenológicos definidos previamente. Foram descartados `326` recortes contendo áreas urbanas/edificações, açudes, afloramentos rochosos (lajedos), nuvens residuais ou fronteiras divididas meio a meio entre classes.

4. **Desafios encontrados na coleta e soluções adotadas:**
   - **Desbalanceamento inicial:** a primeira rodada de `1.000` candidatos (estratificada apenas por tercis de `BSI`) resultou em maioria de `caatinga_seca` (`640`) frente a `area_desmatada` (`173`), refletindo o predomínio de vegetação nativa nos municípios amostrados. A adição da etapa complementar de `500` candidatos direcionados elevou `area_desmatada` para `532`, equilibrando o conjunto (`54,7%` vs. `45,3%`).
   - **Ruído e classes fora do escopo:** áreas urbanas, estradas largas, corpos d'água, lajedos e recortes de borda `50/50` foram removidos na triagem (`326` descartes) para reduzir ruído de rótulo.
   - **Borda de órbita com `nodata` (Irauçuba):** cenas parciais de borda de órbita apresentavam cobertura de nuvem próxima de zero, mas grande fração sem dados. O filtro `s2:nodata_pixel_percentage < 40` na busca STAC combinado à checagem efetiva da banda `SCL` na ROI resolveu a seleção de cenas inteiras.
   - **Calibração radiométrica (Baseline `05.11`):** cenas Sentinel-2 L2A pós-2022 incluem offset `+1000` nos valores brutos (DN); aplicar a subtração do `BOA_ADD_OFFSET` evitou distorção nas reflectâncias e nos índices `NDVI`, `BSI` e `NDTI`.

---

## 4. Distribuição Final e Divisão Espacial (Sem Vazamento)

Para evitar vazamento por autocorrelação espacial, a divisão entre treino, validação e teste foi realizada **estritamente por município**:

| Conjunto | Municípios | `caatinga_seca` (0) | `area_desmatada` (1) | Total |
|---|---|---:|---:|---:|
| **Treino (`train`)** | Quixadá, Tauá, Irauçuba | 411 | 267 | **678** |
| **Validação (`val`)** | Jaguaribe | 115 | 138 | **253** |
| **Teste (`test`)** | Campos Sales | 116 | 127 | **243** |
| **Total** | **5 municípios** | **642 (54,7%)** | **532 (45,3%)** | **1.174** |

- **Distância geodésica (Haversine) mínima entre amostras de conjuntos distintos:**
  - Treino ↔ Teste: **`82,43 km`**

---

## 5. Arquivos e Formatos

- **`dataset_caatinga_s2.npz`:** arquivo comprimido NumPy contendo:
  - `X_dry`: `float32` com shape `(1174, 6, 32, 32)` em reflectância de superfície `[0, 1]`, ordem de canais `[B02, B03, B04, B08, B11, B12]`.
  - `X_wet`: `float32` com shape `(1174, 3, 32, 32)` com o RGB da estação chuvosa `[B04, B03, B02]`.
  - `y`: `int64` com shape `(1174,)` (`0 = caatinga_seca`, `1 = area_desmatada`).
  - `splits`: `('train' | 'val' | 'test')` para cada amostra.
  - `municipios` e `patch_ids`: identificadores de rastreabilidade.
- **`imagens_png/{train,val,test}/{caatinga_seca,area_desmatada}/`:** recortes PNG 8-bit em cor natural da estação seca (`B04-B03-B02`) com escala radiométrica global fixa (`[0.01, 0.30]`, `gamma=0.85`).
- **`imagens_swir_png/{train,val,test}/{caatinga_seca,area_desmatada}/`:** recortes PNG 8-bit em falsa-cor SWIR da estação seca (`R=B11`, `G=B08`, `B=B04`) com escala radiométrica global fixa.
- **`metadata_dataset.csv`:** coordenadas geográficas (`lat`, `lon` em `EPSG:4326`), datas das cenas, médias dos índices espectrais (`ndvi_mean`, `bsi_mean`, `ndti_mean`), classe e partição (`split`) de cada amostra.

---

## 6. Licença, Ética e Limitações

- **Atribuição:** *Contém dados Copernicus Sentinel modificados (2025).* Os dados originais Sentinel-2 são de acesso aberto e gratuito conforme a política de dados do programa Copernicus/ESA.
- **Ética e privacidade (LGPD):** na resolução espacial de `10 m/pixel`, não há identificação de pessoas, veículos, placas ou dados pessoais.
- **Limitações conhecidas:** o conjunto foca na distinção rural entre Caatinga seca preservada e solo exposto/desmatado, assumindo filtragem prévia de núcleos urbanos, corpos d'água e coberturas de nuvem. Áreas de Caatinga arbustiva naturalmente muito esparsa sobre substrato arenoso permanecem como os casos de maior proximidade espectral entre as classes.
