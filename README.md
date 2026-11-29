# Biomedical Discovery Patform

This repository provides a testbench agent for evaluating language models as orchestrators in tool-first architectures along with a custom bechmark dataset and evaluation methadologies. It combines DEE2/DESeq2 differential expression workflows, local STRING network analysis, PrimeKG/Neo4j graph queries, pathway enrichment, literature retrieval, L1000CDS2/PubChem lookups, and structure-oriented druggability utilities.

The repository can be run in two ways:

- Streamlit app: quick local UI from `app.py`.
- Full web app: FastAPI backend plus React/Vite frontend.

## Prerequisites

- Python 3.11 or newer
- Conda or Miniconda
- Node.js 18 or newer, for the React frontend
- R and `Rscript`, for DEG analysis
- Neo4j, for PrimeKG graph queries
- At least one supported LLM provider key, unless using Ollama locally

On Windows, run the commands below from PowerShell at the repository root.

## Conda Environment Setup

```powershell
conda create -n gea-agent python=3.11 -y
conda activate gea-agent
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use this same environment whenever you run the Streamlit app, FastAPI backend, tests, or evaluator scripts:

```powershell
conda activate gea-agent
```

## Environment Configuration

Create a local `.env` file in the repository root. Do not commit this file.

```env
# LLM provider: auto, claude, gemini, gemma, ollama
LLM_PROVIDER=<model_choice>

# Set the key for the provider you use
ANTHROPIC_API_KEY=<your_key_here>
GOOGLE_API_KEY=<your_key_here>

# Optional model overrides
CLAUDE_MODEL=claude-sonnet-5
GEMINI_MODEL=gemini-2.5-flash
HALLUCINATION_JUDGE_MODEL=gemini-3.5-flash

# Ollama, if using local models
OLLAMA_BASE_URL=http://localhost:11434

# Neo4j / PrimeKG
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=<username>
NEO4J_PASSWORD=<your_password_here>
NEO4J_DATABASE=<database_name>

# DEE2 / DESeq2
RSCRIPT_EXECUTABLE=<Rscript_path>

# STRING local network
STRING_GRAPH_CACHE_PATH=string_full_graph.pkl
STRING_FORCE_REBUILD=1

# Optional backend database location
GEA_DB_PATH=backend\data\gea.sqlite3

# Optional LangSmith evaluator/tracing tools
LANGSMITH_API_KEY=<your_key_here>
LANGSMITH_TRACING=true
```

Only one hosted LLM key is required if `LLM_PROVIDER` is set to that provider. With `LLM_PROVIDER=auto`, the agent chooses the first available configured provider.

## Download STRING Database Files

The local STRING network builder uses two files:

- `9606.protein.info.v12.0.txt`
- `9606.protein.links.v12.0.min900.txt`

Download the human STRING v12.0 protein info and protein links files from the STRING downloads page. Keep the default paths expected by the project:

```text
9606.protein.info.v12.0.txt\9606.protein.info.v12.0.txt
9606.protein.links.v12.0.min900.txt\9606.protein.links.v12.0.min900.txt
```

The graph builder is implemented in `gea_agent/tools/string_local_graph.py`. It uses:

- the protein info file to map STRING protein IDs to gene symbols
- the protein links file to build weighted NetworkX edges from `combined_score`

Default mode is `seed_1hop_closed`, which scans the links file around seed genes. The optional `string_full_graph.pkl` cache is only used in `STRING_LOCAL_MODE=full`.

To rebuild the full graph cache:

```env
STRING_LOCAL_MODE=full
STRING_FORCE_REBUILD=1
```

Run one graph query once, then set `STRING_FORCE_REBUILD=0`.

## Configure PrimeKG in Neo4j

1. Download and install Neo4j for your operating system.
2. During setup, create or note the Neo4j username and password. Add the same values to `.env` as `NEO4J_USERNAME` and `NEO4J_PASSWORD`.
3. Create a new Neo4j database named `primekg`.
4. Download the PrimeKG `kg.csv` file:

```text
https://dataverse.harvard.edu/api/access/datafile/6180620
```

5. Copy `kg.csv` into the Neo4j import directory for the `primekg` database.
6. Open Neo4j Browser, select the `primekg` database, and run the setup queries below.

Create the uniqueness constraint:

```cypher
CREATE CONSTRAINT entity_id
IF NOT EXISTS
FOR (n:Entity)
REQUIRE n.id IS UNIQUE;
```

Run the initial import query:

```cypher
LOAD CSV WITH HEADERS
FROM 'file:///kg.csv' AS row

MERGE (x:Entity {
    id: row.x_id
})

SET
    x.name = row.x_name,
    x.type = row.x_type

MERGE (y:Entity {
    id: row.y_id
})

SET
    y.name = row.y_name,
    y.type = row.y_type

MERGE (x)-[:RELATED_TO]->(y);
```

After loading, verify Neo4j can see the graph:

```cypher
MATCH (n) RETURN count(n) AS nodes;
MATCH ()-[r]->() RETURN count(r) AS relationships;
```

The agent queries PrimeKG through `gea_agent/tools/primekg.py`. It expects the configured Neo4j database to contain the loaded PrimeKG nodes and relationships.

## Configure R / DEE2 / DESeq2

The DEG workflow is run by `GEA/dee2_t2d.R` through `Rscript`. Install the required R packages:

```r
install.packages(c("BiocManager", "jsonlite", "XML"))
BiocManager::install(c(
  "getDEE2",
  "DESeq2",
  "org.Hs.eg.db",
  "AnnotationDbi"
))
```

Confirm `RSCRIPT_EXECUTABLE` in `.env` points to `Rscript.exe` on Windows or `Rscript` on macOS/Linux.

The supported DEG workflow expects:

- one or more SRP accessions
- exact control and test cohort labels
- optional `log2fold` and `padj` thresholds

DEE2 metadata is cached under `GEA/cache/`.

## Run the Streamlit App

```powershell
conda activate gea-agent
streamlit run app.py
```

Streamlit will print the local URL, usually:

```text
http://localhost:8501
```

## Run the Full Web App

Start the backend:

```powershell
conda activate gea-agent
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Install and run the frontend in a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open:

```text
http://localhost:5173
```

The frontend defaults to `http://localhost:8000` for the API. To point it somewhere else, create `frontend/.env`:

```env
VITE_API_URL=http://localhost:8000
```


## Main Capabilities

- DEG analysis over DEE2 SRP datasets using DESeq2
- SRP/GSE metadata lookup for choosing cohort labels
- Enrichr/gget pathway enrichment
- Random Walk with Restart over a local STRING graph
- PrimeKG graph question answering through Neo4j
- OpenTargets association and drug lookups
- L1000CDS2 perturbation signature queries
- PubChem compound lookup
- Literature retrieval and synthesis
- Protein structure visualization and druggability analysis

## Troubleshooting

If STRING graph construction returns no edges, check that both STRING files exist and that seed genes map to the protein info file. Also confirm `STRING_REQUIRED_SCORE` matches the links file you downloaded.

If PrimeKG queries fail, check that Neo4j is running, the database name is correct, and the graph has nodes and relationships.

If DEG analysis fails, confirm R package installation, `RSCRIPT_EXECUTABLE`, and the exact control/test labels from DEE2 metadata.

If LLM calls fail, verify `LLM_PROVIDER` and the matching API key. For Ollama, verify the model is pulled and the Ollama server is running.

If the frontend cannot connect, make sure the backend is running on port `8000` or set `VITE_API_URL` in `frontend/.env`.

### Code usage
Detailed instructions on how to use the codes are provided. For any queries related to code usage, contact the corresponding author for more information.

### Copyright Notice
BiologicalDiscoveryAgent code repository is a TCS proprietary resource and should be used for academic purposes only. The contents of this repository should not be used for any commercial purpose without the consent of ALL the authors involved. By downloading and utilizing the scripts, the user consents that any and all Intellectual Property derived from the BiologicalDiscoveryAgent code repository is fully owned by TCS in the associated jurisdictions. BiologicalDiscoveryAgent code repository usage without citation will be considered illegal.

### Citation
Please cite this article if you use the codes in this repository for your research.

### License: Creative Commons Attribution Non Commercial No Derivatives 4.0 International


