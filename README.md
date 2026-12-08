# Mapping Gene-Regulatory Network Influence on Neural Network Connectivity

The repository contains code accompanying the following paper: Bhaskaurni, Kondapani, Hunter, Mapping Gene-Regulatory Network Influence on Neural Network Connectivity in C.
elegans (2026).

If you use this repository in any fashion in your own work, please cite our work according to the `CITATION.cff`.

# Contents

- [Contents](#contents)
- [Getting Started](#getting-started)
  - [Repository layout](#repository-layout)
  - [Installing](#installing)
- [Other Information](#other-information)
  - [Authors](#authors)
  - [License](#license)

# Getting started

The following code contains the raw data and analysis steps done to generate the figures used in the paper below. 

## Repository layout

| Path | Role |
|---|---|
| `code/preprocessing.ipynb` | File that preprocesses the data |
| `code/analysis1.ipynb` | Code to conduct analysis 1 | 
| `code/analysis3.ipynb` | Code to conduct analysis 2 |
| `data/021821_stringent_threshold4.csv` | Expression Data | 
| `data/TFLink_Caenorhabditis_elegans_interactions_All_GMT_proteinName_v1.0.gmt` | Transcription Factor Data |
| `figures/analysis1/` | Analysis 1 Results | 
| `figures/analysis3/` | Analysis 2 Results |

## Installation

```bash
pip install -r requirements.txt
```

# Other information

## Authors

## License

This project is licensed under the [BSD-3 License](LICENSE) - see the [LICENSE](LICENSE) file for details.
