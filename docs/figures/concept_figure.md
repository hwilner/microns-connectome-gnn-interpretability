# Concept figure — opening the black box of connectome GNNs

The concept figure of this repository is
[`01-concept-schematic.svg`](01-concept-schematic.svg). It is drawn by
[`tools/make_concept_figure.py`](../../tools/make_concept_figure.py) with
the standard library only, so every label is legible text and the figure
can be rebuilt and compared byte for byte with
`python tools/make_concept_figure.py --check`.

The Mermaid block below is the editable source of the same diagram. The
node titles are the titles of the boxes in the rendered figure, and
`python tools/check_docs.py` fails when the two drift apart.

```mermaid
flowchart TD
    W["Connectome graph"] --> G["Trained GNN (black box)"]
    G --> P["Tuning prediction"]
    G --> IG["Integrated gradients"]
    G --> GE["GNNExplainer"]
    IG --> M["Ranked wiring motifs"]
    GE --> M
    M --> AB["Ablation test"]
    M -. compare .-> L["Known wiring rules"]
```

The schematic of the data the analysis consumes is
[`02-data-collection.png`](02-data-collection.png); it is a raster
illustration, so its labels are not checked against its source.
