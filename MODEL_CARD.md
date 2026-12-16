---
library_name: neogfm
license: apache-2.0
pipeline_tag: graph-ml
tags:
- graph-foundation-model
---

# NeoGFM

A graph foundation model for node classification, regression and link prediction, trained entirely on synthetic graphs. 

- Paper: https://arxiv.org/abs/2612.25112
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
from sklearn.metrics import roc_auc_score
from torch_geometric.datasets import HeterophilousGraphDataset

from neogfm import GraphFM, predict_nodes

device = "cuda" if torch.cuda.is_available() else "cpu"
model = GraphFM.from_pretrained("neo4j/NeoGFM").to(device)

# 11,758 nodes, 519,000 edges, 10 features
data = HeterophilousGraphDataset("data", "Tolokers")[0]
context = data.train_mask[:, 0].nonzero().flatten()  # 5,879 labeled nodes
query = data.test_mask[:, 0].nonzero().flatten()  # 2,940 test nodes
# About 27 s on CPU
probs = predict_nodes(model, data.x, data.edge_index, data.y[context], context, query)
print(f"Tolokers AUC: {roc_auc_score(data.y[query], probs[:, 1]):.3f}")
```

For classes, `predict_nodes` returns the probabilities of the classes of the train
targets in sorted order. For float targets, it returns regression predictions in the
units of the train targets.

## Link prediction

```python
from torch_geometric import seed_everything
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import RandomLinkSplit

from neogfm import predict_links

data = Planetoid("data", "Cora")[0]  # 2,708 nodes, 5,278 edges, 1,433 features
seed_everything(0)
split = RandomLinkSplit(
    num_val=0.05, num_test=0.1, is_undirected=True, add_negative_train_samples=False
)
observed, context, query = split(data)
# 526 context and 1,054 test node pairs.
# About 6s on a CPU
probs = predict_links(
    model,
    data.x,
    observed.edge_index,
    context.edge_label_index,
    context.edge_label,
    query.edge_label_index,
)
print(f"Cora link AUC: {roc_auc_score(query.edge_label, probs):.3f}")
```

The context pairs are labeled edges and non-edges. They must not be among the observed
edges.

## Citation

NeoGFM: A Prior-Fitted Graph Foundation Model for Node and Link Tasks, https://arxiv.org/abs/2612.25112

## License

Apache 2.0.
