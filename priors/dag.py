import random

import torch

from priors.utils import log_uniform_int, sample_tnlu


MAX_DAG_SAMPLES = 1000


def sample_dag_settings(
    dag_types: list[str],
    num_layers_tnlu: list[float],
    skip_edges_prob: float,
    num_variables_range: list[int],
    cauchy_offset: float,
    redirection_gamma: list[float],
    reverse_prob: float,
    union_prob: float,
    union_num_dags_range: list[int],
) -> list[dict[str, object]]:
    """Sample the settings of the DAG of one SCM, from the [data.scm.dag] settings of the config.

    The DAG is the union of disjoint DAGs, each with its own settings (see _sample_one_dag_settings):
    with `union_prob` a uniform number in `union_num_dags_range` of them, and otherwise one.

    Returns: the settings of each DAG of the union.
    """
    num_dags = (
        random.randint(*union_num_dags_range) if random.random() < union_prob else 1
    )
    return [
        _sample_one_dag_settings(
            dag_types,
            num_layers_tnlu,
            skip_edges_prob,
            num_variables_range,
            cauchy_offset,
            redirection_gamma,
            reverse_prob,
        )
        for _ in range(num_dags)
    ]


def _sample_one_dag_settings(
    dag_types: list[str],
    num_layers_tnlu: list[float],
    skip_edges_prob: float,
    num_variables_range: list[int],
    cauchy_offset: float,
    redirection_gamma: list[float],
    reverse_prob: float,
) -> dict[str, object]:
    """Sample the settings of one DAG. The DAG type is uniform over `dag_types`:

    - layered: a root and a chain of layers, as a MLP SCM. The number of layers is TNLU, and the layers have skip edges with `skip_edges_prob`.
    - cauchy.
    - growing_network: Growing network with redirection. The redirection probability is Gamma(shape, rate) with `redirection_gamma` = [shape, rate], at most 1. The edges are reversed with `reverse_prob`.

    The number of variables of a cauchy or growing_network DAG is log-uniform in
    `num_variables_range`.
    """
    dag_type = random.choice(dag_types)
    settings = {"dag_type": dag_type}
    if dag_type == "layered":
        return settings | {
            "num_layers": round(sample_tnlu(*num_layers_tnlu)),
            "skip_edges": random.random() < skip_edges_prob,
        }
    settings["num_variables"] = log_uniform_int(*num_variables_range)
    if dag_type == "cauchy":
        settings["offset"] = (
            cauchy_offset + torch.distributions.Cauchy(0.0, 1.0).sample().item()
        )
    if dag_type == "growing_network":
        shape, rate = redirection_gamma
        settings["redirection_prob"] = min(1.0, random.gammavariate(shape, 1 / rate))
        settings["reverse"] = random.random() < reverse_prob
    return settings


def layered_dag(num_layers: int, skip_edges: bool) -> list[list[int]]:
    """DAG with one root and a chain of `num_layers` layers.

    Variable 0 is the root. Variable i reads variable i - 1, or with `skip_edges` all variables
    before it.

    Returns: the parents of variable i is a list of variable ids at index i.
    """
    return [[]] + [
        list(range(i)) if skip_edges else [i - 1] for i in range(1, num_layers + 1)
    ]


def cauchy_dag(num_variables: int, offset: float) -> list[list[int]]:
    """DAG with Cauchy edge probabilities.

    Each variable j has an in-importance a_j and an out-importance b_j from a standard Cauchy. The
    edge i -> j, for i < j, is in the DAG with probability sigmoid(offset + b_i + a_j). So some
    variables have many children or many parents, and the density of the DAG varies a lot.

    Returns: the parents of variable i is a list of variable ids at index i.
    """
    in_importance, out_importance = torch.distributions.Cauchy(0.0, 1.0).sample(
        (2, num_variables)
    )
    probs = torch.sigmoid(offset + out_importance[:, None] + in_importance[None, :])
    edges = (torch.rand(num_variables, num_variables) < probs).triu(diagonal=1)
    return [edges[:, j].nonzero().flatten().tolist() for j in range(num_variables)]


def growing_network_dag(
    num_variables: int, redirection_prob: float, reverse: bool
) -> list[list[int]]:
    """DAG created by growing network with redirection.

    Variable s >= 1 links to a uniform earlier variable t, or, with `redirection_prob`, to the
    variable that t links to. The edge points from s to t, as in networkx `gnr_graph`. So each
    variable has at most one child, variable 0 is the only sink, and the variables that no
    variable links to are the roots. The variables are numbered in reverse, so that the parents
    of a variable come before it.

    With `reverse`, the edge points from t to s. So each variable has one parent, and variable 0
    is the only root.

    Returns: the parents of variable i is a list of variable ids at index i.
    """
    targets = [0]
    for source in range(1, num_variables):
        target = random.randrange(source)
        if target > 0 and random.random() < redirection_prob:
            target = targets[target]
        targets.append(target)
    if reverse:
        return [[]] + [[target] for target in targets[1:]]
    parents = [[] for _ in range(num_variables)]
    for source in reversed(range(1, num_variables)):
        parents[num_variables - 1 - targets[source]].append(num_variables - 1 - source)
    return parents


def num_roots(parents: list[list[int]]) -> int:
    """The number of roots of a DAG, the variables without parents."""
    return sum(not variable_parents for variable_parents in parents)


def _roots_first(parents: list[list[int]]) -> list[list[int]]:
    """The same DAG, numbered so that the roots come first. The other variables keep their order."""
    order = sorted(range(len(parents)), key=lambda i: len(parents[i]) > 0)
    new_index = {old: new for new, old in enumerate(order)}
    return [sorted(new_index[parent] for parent in parents[old]) for old in order]


def _union(dags: list[list[list[int]]]) -> list[list[int]]:
    """One DAG with the variables of all `dags` and no edges between them.

    The variables of each DAG keep their order, after the variables of the DAGs before it.
    """
    parents, offset = [], 0
    for dag in dags:
        parents += [[offset + parent for parent in ps] for ps in dag]
        offset += len(dag)
    return parents


def _sample_one_dag(settings: dict[str, object]) -> list[list[int]]:
    """The parents of each variable of one DAG with the given settings (see _sample_one_dag_settings)."""
    if settings["dag_type"] == "layered":
        return layered_dag(settings["num_layers"], settings["skip_edges"])
    if settings["dag_type"] == "cauchy":
        return cauchy_dag(settings["num_variables"], settings["offset"])
    return growing_network_dag(
        settings["num_variables"], settings["redirection_prob"], settings["reverse"]
    )


def sample_dag(settings: list[dict[str, object]]) -> list[list[int]]:
    """The parents of each variable of the union of disjoint DAGs, one with each of the
    `settings` (see sample_dag_settings).

    The variables are in topological order, with the roots first: the parents of a variable come
    before it, and a variable is a root if it has no parents.
    """
    return _roots_first(_union([_sample_one_dag(s) for s in settings]))


def sample_dag_with_edges(
    **dag_config: object,
) -> tuple[list[dict[str, object]], list[list[int]]]:
    """The settings (see sample_dag_settings) and the parents (see sample_dag) of a DAG with at least one edge.

    The DAG is sampled again from the same settings while it has no edge, at most
    MAX_DAG_SAMPLES times, and then the settings are sampled again, because a Cauchy
    offset far below zero gives an edge almost never.
    """
    while True:
        settings = sample_dag_settings(**dag_config)
        for _ in range(MAX_DAG_SAMPLES):
            parents = sample_dag(settings)
            if num_roots(parents) < len(parents):
                return settings, parents
