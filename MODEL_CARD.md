---
library_name: neogfm
license: apache-2.0
pipeline_tag: graph-ml
tags:
- graph-foundation-model
---

# NeoGFM

A graph foundation model for node classification, regression and link prediction, trained entirely on synthetic graphs. 

- Code: https://github.com/neo4j/graph-foundation-models
- Parameters: 33.5M
- Training data: Synthetically generated graphs

## Installation

Python 3.13:

```bash
pip install git+https://github.com/neo4j/graph-foundation-models
```

## Node classification and regression

```python
import torch
from torch_geometric.datasets import Planetoid

from neogfm import GraphFM, predict_nodes

device = "cuda" if torch.cuda.is_available() else "cpu"
model = GraphFM.from_pretrained("neo4j/NeoGFM").to(device)

data = Planetoid("data", "Cora")[0]
context = data.train_mask.nonzero().flatten()
query = data.test_mask.nonzero().flatten()
probs = predict_nodes(
    model, data.x, data.edge_index, data.y[context], context, query
)
accuracy = (probs.argmax(dim=1) == data.y[query]).float().mean()
```

For classes, `predict_nodes` returns the probabilities of the classes of the train
targets in sorted order. For float targets, it returns regression predictions in the
units of the train targets.

## Link prediction

```python
from torch_geometric.transforms import RandomLinkSplit

from neogfm import predict_links

split = RandomLinkSplit(
    num_val=0.05, num_test=0.1, is_undirected=True, add_negative_train_samples=False
)
observed, context, query = split(data)
probs = predict_links(
    model,
    data.x,
    observed.edge_index,
    context.edge_label_index,
    context.edge_label,
    query.edge_label_index,
)
```

The context pairs are labeled edges and non-edges. They must not be among the observed
edges.

## License

Apache 2.0.
