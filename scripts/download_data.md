# Descarga de datos

## IRD-Dataset (principal)
1. Ir a https://zenodo.org y buscar "IRD-Dataset road damage"
   (DOI declarado en el documento base: 10.5281/zenodo.21370736)
2. Descargar el .zip y descomprimir en `data/raw/ird/`

## CONCORNET2023 (validación local, México)
1. Buscar "CONCORNET2023" en Zenodo o en el repositorio del autor
2. Descomprimir en `data/raw/concornet/`

## Estructura esperada tras descomprimir (aprox.)
data/raw/ird/
├── images/
├── masks/
└── data.yaml

Ajusta `src/prepare_data.py` si el zip trae otra estructura.