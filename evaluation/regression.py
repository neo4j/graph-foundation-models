"""Node regression benchmarks from the BGNN and the Jia-Benson released datasets.

The loaders cache the public source files under data/. The Jia-Benson
node order follows read_network.jl, and their 60/20/20 splits are drawn with numpy
(see split_masks).
"""

import json
import math
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import networkx as nx
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MultiLabelBinarizer
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from evaluation.graphs import Graph, ordered_graph


DATA_DIR = Path(__file__).parents[1] / "data"
BGNN_DATASETS = ("house", "county-unemployment", "vk")
NUM_SPLITS = 10
TRAIN_SHARE = 0.6
JIA_BENSON_DATASETS = (
    "county-income",
    "county-education",
    "county-election",
    "anaheim",
    "chicago",
    "twitch-pt",
)
BGNN_URL = "https://raw.githubusercontent.com/nd7141/bgnn/11290bc8ec5427faa1cb48ec51d947d5f6624b60/datasets.zip"
JIA_BENSON_URL = "https://raw.githubusercontent.com/000Justin000/gnn-residual-correlation/03608b39b0da2c64293ba685213585de4ff8291f/datasets"


def _cached_file(path: Path, url: str) -> Path:
    """Download a missing benchmark input, publishing it only after the download finishes."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(path), progress=False)
    return path


def _source(name: str) -> Path:
    """Return one raw file from the Jia-Benson released datasets."""
    return _cached_file(
        DATA_DIR / "gnn-residual-correlation" / "datasets" / name,
        f"{JIA_BENSON_URL}/{name}",
    )


def _graph(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> Data:
    """Build an undirected graph with continuous targets and zero-based node IDs."""
    return Data(
        x=torch.tensor(x, dtype=torch.float32),
        y=torch.tensor(y, dtype=torch.float32),
        edge_index=to_undirected(
            torch.tensor(edges.T, dtype=torch.long), num_nodes=len(y)
        ),
    )


def load_bgnn(names: list[str]) -> list[Graph]:
    """Load the five released BGNN masks per task; keep targets in publication units."""
    graphs = []
    with ZipFile(_cached_file(DATA_DIR / "bgnn-datasets.zip", BGNN_URL)) as archive:
        for name in names:
            folder = "datasets/" + ("county" if name == "county-unemployment" else name)
            with archive.open(f"{folder}/graph.graphml") as f:
                network = nx.read_graphml(f, node_type=int)
            x, y = (
                pd.read_csv(archive.open(f"{folder}/{field}.csv")).to_numpy()
                for field in ("X", "y")
            )
            data = _graph(x, y.ravel(), np.array(network.edges))
            masks = json.loads(archive.read(f"{folder}/masks.json"))
            for mask in masks.values():
                train, test, val = (mask[key] for key in ("train", "test", "val"))
                order = torch.tensor(train + test + val)
                graphs.append(
                    ordered_graph(
                        name, data, order, len(train), len(test), raw_targets=True
                    )
                )
    return graphs


def _county(target: str) -> Data:
    """Read 2012 county covariates in sorted FIPS order, with the target column withheld."""
    adj = pd.read_csv(
        _source("election/adjacency.txt"),
        sep="\t",
        header=None,
        usecols=[1, 3],
        encoding="latin1",
    )
    edges = adj.ffill().to_numpy(dtype=int)
    fips = np.unique(edges)
    fields = {
        "income": ["MedianIncome2012"],
        "population": ["R_NET_MIG_2012", "R_birth_2012", "R_death_2012"],
        "education": ["BachelorRate2012"],
        "unemployment": ["Unemployment_rate_2012"],
        "election": ["dem_2012", "gop_2012"],
    }
    tables = []
    for file, columns in fields.items():
        key = "fips_code" if file == "election" else "FIPS"
        table = pd.read_csv(
            _source(f"election/{file}.csv"), usecols=[key, *columns], thousands=","
        )
        tables.append(table.set_index(key)[columns].reindex(fips))
    values = pd.concat(tables, axis=1)
    column = {
        "income": "MedianIncome2012",
        "education": "BachelorRate2012",
        "election": "margin",
    }[target]
    observed = values["dem_2012" if target == "election" else column].notna()
    values = values.fillna(values.mean())
    dem, gop = values.pop("dem_2012"), values.pop("gop_2012")
    values["margin"] = (gop - dem) / (gop + dem)
    y = values.pop(column)
    data = _graph(values.to_numpy(), y.to_numpy(), np.searchsorted(fips, edges))
    data.observed_target = torch.tensor(observed.to_numpy())
    return data


def _county_context(data: Data, train: torch.Tensor) -> Data:
    """Fill missing context targets from observed train labels; retain the reference test targets."""
    observed = data.observed_target[train]
    y = data.y.clone()
    y[train[~observed]] = y[train[observed]].mean()
    return Data(x=data.x, y=y, edge_index=data.edge_index)


def _traffic(name: str) -> Data:
    """Build the authors' lane graph in (source, destination) order, merging both incidence relations."""
    anaheim = name == "anaheim"
    city = "Anaheim" if anaheim else "ChicagoSketch"
    prefix = f"transportation/{city}/{city}"
    lanes = (
        pd.read_csv(
            _source(f"{prefix}_net.tntp"),
            sep=r"\s+",
            header=None,
            skiprows=8 if anaheim else 7,
            usecols=[0, 1, 2, 3, 4, 7],
        )
        .set_index([0, 1])
        .sort_index()
    )
    if not anaheim:
        lanes = lanes.loc[
            (lanes.index.get_level_values(0) >= 388)
            & (lanes.index.get_level_values(1) >= 388)
        ]
    target_col = 3 if anaheim else 2
    flows = pd.read_csv(
        _source(f"{prefix}_flow.tntp"),
        sep=r"\s+",
        header=None,
        skiprows=6 if anaheim else 1,
        usecols=[0, 1, target_col],
    ).set_index([0, 1])
    intersections = {}
    for i, (source, destination) in enumerate(lanes.index):
        for node in (source, destination):
            intersections.setdefault(node, []).append(i)
    edges = [
        pair
        for incident in intersections.values()
        for pair in combinations(incident, 2)
    ]
    return _graph(
        lanes.to_numpy(), flows.loc[lanes.index, target_col].to_numpy(), np.array(edges)
    )


def _twitch() -> Data:
    """Project binary attributes on the eight uncentered singular vectors of all six locales."""
    blocks = {}
    for locale in ("DE", "ENGB", "ES", "FR", "PTBR", "RU"):
        path = _source(f"twitch/{locale}/musae_{locale}_features.json")
        features = json.loads(path.read_text())
        blocks[locale] = [features[str(i)] for i in range(len(features))]
    encoder = MultiLabelBinarizer(sparse_output=True)
    attributes = encoder.fit_transform(
        [row for block in blocks.values() for row in block]
    )
    svd = TruncatedSVD(n_components=8, algorithm="arpack", random_state=0).fit(
        attributes
    )
    x = svd.transform(encoder.transform(blocks["PTBR"])) * np.sign(
        svd.components_.sum(axis=1)
    )
    prefix = "twitch/PTBR/musae_PTBR"
    targets = pd.read_csv(_source(f"{prefix}_target.csv")).sort_values("new_id")
    edges = pd.read_csv(_source(f"{prefix}_edges.csv")).to_numpy()
    return _graph(x, np.log1p(targets["views"].to_numpy()), edges)


def split_masks(num_nodes: int) -> np.ndarray:
    """The 60/20/20 masks of NUM_SPLITS seeds, (NUM_SPLITS, num_nodes) with 0 for a train node, 1 for a validation node and 2 for a test node.

    The masks follow rand_split of the Jia-Benson code: a random permutation, whose first
    ceil(0.6 num_nodes) nodes are train nodes, the first half of the rest validation nodes
    and the second half test nodes. Their Julia draws cannot be reproduced here, so each
    mask is a fresh draw of numpy.random.default_rng with its index as the seed.
    """
    masks = np.empty((NUM_SPLITS, num_nodes), dtype=np.uint8)
    num_train = math.ceil(TRAIN_SHARE * num_nodes)
    num_validation = (num_nodes - num_train) // 2
    for seed, mask in enumerate(masks):
        order = np.random.default_rng(seed).permutation(num_nodes)
        mask[order[:num_train]] = 0
        mask[order[num_train : num_train + num_validation]] = 1
        mask[order[num_train + num_validation :]] = 2
    return masks


def load_jia_benson(names: list[str]) -> list[Graph]:
    """Load the NUM_SPLITS transductive 60/20/20 splits of each task (see split_masks)."""
    graphs = []
    for name in names:
        source = "county" if name.startswith("county-") else name
        if source == "county":
            data = _county(name.removeprefix("county-"))
        elif name == "twitch-pt":
            data = _twitch()
        else:
            data = _traffic(name)
        for mask in split_masks(len(data.y)):
            train, val, test = (np.flatnonzero(mask == i) for i in range(3))
            order = torch.from_numpy(np.concatenate([train, test, val]))
            split = data
            if source == "county":
                split = _county_context(data, torch.from_numpy(train))
            graphs.append(ordered_graph(name, split, order, len(train), len(test)))
    return graphs
