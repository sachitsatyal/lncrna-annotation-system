# lncRNA Functional Annotation System

Ask a question about any human lncRNA or microRNA in plain English, such as "What is the secondary structure of MALAT1?", "Which lncRNAs are targeted by miR-21?" or "What proteins does H19 interact with?", and get an answer built from real data: sequences from GENCODE and miRBase, folding from ViennaRNA, and 13,635 experimentally recorded interactions from NPInter. Each answer shows its evidence and a confidence score based on how strong the supporting experiments are, so you can see why the system believes what it says.

A general-purpose LLM answers questions like these from memory and can invent sequences, structures or binding partners. Here the LLM only plans the work and writes up the result; the facts come from the agents and the databases behind them.

**Built with:** Python, Llama 3.3 70B via the Groq API, custom multi-agent orchestration, ViennaRNA (RNA secondary structure and minimum free energy), Biopython, NetworkX (evidence graph), pandas, Ensembl REST API, Streamlit, matplotlib, Git LFS.

An orchestrator built on Llama 3.3 70B (served by Groq) reads the question, works out which RNA it is about and what is being asked, and sends it to the four specialist agents it needs. Their results are assembled into an evidence graph, scored by how strong the supporting experiments are, and passed back to the LLM to write the answer.

This is the early version of **GAM-RAG**, a multi-agent system for annotating Alzheimer's disease-associated lncRNAs that I presented as a poster at the Alzheimer's Association International Conference (AAIC) 2026. GAM-RAG grew this design to 8 agents and added retrieval over graph embeddings from FALCON, my graph neural network for lncRNA function. This repository holds the earlier, general-purpose prototype from my Ph.D. work at the University of Texas at Arlington (October 2025). It is shared to show the approach, not as production software.

## How it works

```
question
   │
   ▼
Orchestrator (Llama 3.3 70B)  ──►  query type (lncRNA, miRNA or reverse), entity, intent
   │
   ├──► Sequence agent       GENCODE v46 lncRNA transcripts, miRBase, Ensembl REST
   ├──► Structure agent      secondary structure and minimum free energy (ViennaRNA)
   ├──► Interaction agent    NPInter v5: lncRNA–protein and lncRNA–miRNA interactions
   └──► Expression agent     genomic location and transcript details (Ensembl REST)
   │
   ▼
Evidence graph (NetworkX)  ──►  confidence score  ──►  answer written by the LLM, with a prompt for each intent
```

- **Seven intents:** structure, minimum free energy, sequence, location, interaction, expression and general overview. Each intent has its own answer prompt, so a structure question gets dot-bracket notation and stem counts rather than a generic summary.
- **Reverse queries:** "Which lncRNAs bind miR-21?" searches from the partner side.
- **Name lookup:** if a gene name is not found, the system suggests close matches.
- **Literature agent (not yet wired in):** `src/literature_agent.py` searches PubMed through NCBI E-utilities, but the current pipeline does not call it when answering.

### Confidence scoring

Each interaction edge is scored by the experimental method that supports it in NPInter, and the answer reports the average and the number of high-confidence edges (0.85 or above).

| Method | Score |
|---|---|
| CLIP-based (PAR-CLIP, HITS-CLIP, iCLIP, eCLIP) | 0.95 |
| Immunoprecipitation (RIP, ChIRP, RAP, CHART) | 0.90 |
| Luciferase or reporter assay | 0.80 |
| qPCR | 0.75 |
| Western or Northern blot | 0.70 |
| Pull-down or co-IP | 0.65 |
| Other experimental method | 0.60 |
| Unknown | 0.50 |

These weights are fixed rules chosen by evidence type, not learned or calibrated.

## Data

| Source | Used for | In this repository |
|---|---|---|
| [GENCODE v46](https://www.gencodegenes.org/human/release_46.html) lncRNA transcripts and annotation | Sequences and gene index | `data/gencode/` (Git LFS) |
| [miRBase](https://www.mirbase.org/) mature and hairpin sequences | miRNA sequences | `data/mirbase/` (Git LFS) |
| NPInter v5 human interactions | Interaction agent | `data/processed/`: 13,635 human interactions, split into 5,492 lncRNA–miRNA, 2,993 lncRNA–protein and 3,875 lncRNA–mRNA |
| [Ensembl REST API](https://rest.ensembl.org) | Location, transcripts, fallback sequences | Queried live |

The GENCODE and miRBase files are stored with Git LFS. After cloning, run `git lfs pull` to download them, or download the same releases from the links above into the same folders.

## Setup

Requires Python 3 and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/sachitsatyal/lncrna-annotation-system
cd lncrna-annotation-system
git lfs pull
pip install -r requirements.txt

cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# then put your Groq key in .streamlit/secrets.toml

streamlit run app.py
```

The app shows the answer, the evidence graph, the detailed analysis, the raw data and how the query was interpreted, each in its own tab.

To use the system from Python instead:

```python
from src.complete_system import CompleteLncRNASystem

system = CompleteLncRNASystem(groq_api_key="...")
result = system.process_query("What is the structure of MALAT1?")
system.visualize_graph()
```

## Limitations

- **LLM answers can be wrong.** The answer is written by the LLM from the retrieved evidence and is not checked claim by claim. Read the evidence and raw data tabs before relying on it.
- **Interactions come only from NPInter.** An interaction missing from NPInter is reported as absent, not as disproven.
- **Mock fallback data.** If the NPInter files cannot be loaded or read, the interaction agent falls back to a small built-in set of example interactions for six well-known lncRNAs (H19, HOTAIR, MALAT1, MEG3, NEAT1, XIST) and labels the result "Using mock data" or "Using fallback data". Make sure `data/processed/` is present before relying on the results.
- **Structure prediction** uses ViennaRNA minimum free energy folding on the transcript sequence, which is less reliable for very long lncRNAs.
- **Rule-based confidence.** Scores reflect evidence type, not how likely a specific interaction is to be real.

## Citation

If you use this work, please cite the poster:

> Satyal S., Kuo Y.-F., Raji M., Fang X., Gao J. GAM-RAG: a multi-agent AI system for functional annotation of Alzheimer's disease-associated lncRNAs. Poster, Alzheimer's Association International Conference (AAIC), 2026.

## Contact

Sachit Satyal, satyalsachit5@gmail.com, [sachitsatyal.github.io](https://sachitsatyal.github.io)

## License

MIT. See [LICENSE](LICENSE).
