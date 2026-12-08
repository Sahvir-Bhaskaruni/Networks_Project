# Mapping Gene-Regulatory Network Influence on Neural Network Connectivity

The repository contains code accompanying the following paper: Bhaskaurni, Kondapani, Hunter, Mapping Gene-Regulatory Network Influence on Neural Network Connectivity in _C.
elegans_ (2026).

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

The following code contains the raw data and analysis steps done to generate the figures used in the paper below. The preprocessing file needs to be run before analysis 1 or 2. 

The preprocessing file creates the networks that are analyzed in the other files. 

Analysis 1 contains the network-wide anlayses. Anslysis 2 contains the modularity analyses. 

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

all raw data is in `/data`
all code is in `/code`, archived analyses are in `/code/archived_code`
inputs generated from the data prepocessing are in `/code/inputs`
all outputs are in `/figures`

## Installation

```bash
pip install -r requirements.txt
```
## Authors

- Sahvir Bhaskaruni
- Kiran Kondapani
- Michael Hunter

## License

This project is licensed under the [BSD-3 License](LICENSE) - see the [LICENSE](LICENSE) file for details.
