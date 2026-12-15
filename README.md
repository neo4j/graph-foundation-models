# NeoGFM

A graph foundation model for node classification, regression and link prediction, trained entirely on synthetic graphs. 
See [MODEL_CARD.md](MODEL_CARD.md) for the use of the pretrained model.

Model weights: https://huggingface.co/neo4j/NeoGFM

## Use the pretrained model

```bash
pip install git+https://github.com/neo4j/graph-foundation-models
```

```python
from neogfm import GraphFM, predict_links, predict_nodes

model = GraphFM.from_pretrained("neo4j/NeoGFM")
```
