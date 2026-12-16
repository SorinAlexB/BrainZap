"""Planning a training run on a real cluster: links, utilisation, 3D layouts, ZeRO stage choice.

Everything here is arithmetic on round hardware numbers, so it runs on a laptop. The
point is the method: substitute the figures of your own GPUs and network.
"""
from __future__ import annotations

from dataclasses import dataclass

from allreduce_sim import allreduce_time
from sharding_mem import GB, model_state_bytes_per_param


# ---------------------------------------------------------------- links and collectives
def flat_ring_time(n_bytes: float, nodes: int, gpus_per_node: int, nic_gbs: float) -> float:
    """One ring through every GPU of every node; its slowest hop is one NIC between two nodes."""
    return allreduce_time(n_bytes, nodes * gpus_per_node, nic_gbs * GB)


def hierarchical_allreduce_time(n_bytes: float, nodes: int, gpus_per_node: int,
                                nvlink_gbs: float, nic_gbs: float) -> float:
    """Reduce-scatter inside each node, all-reduce across nodes on every NIC at once, all-gather inside.

    Phase 1 and 3 move (g-1)/g * N over NVLink. In phase 2 each local rank owns 1/g of the
    buffer and all-reduces it with the same local rank on the other nodes over its own NIC
    (the "rail"), so g rings of N/g bytes run in parallel.
    """
    g = gpus_per_node
    intra = 2 * (g - 1) / g * n_bytes / (nvlink_gbs * GB)
    inter = allreduce_time(n_bytes / g, nodes, nic_gbs * GB)
    return intra + inter


# ---------------------------------------------------------------- utilisation and budget
def training_flops(n_params: float, tokens: float) -> float:
    """About 6 FLOPs per parameter per token: 2 in the forward pass, 4 in the backward pass."""
    return 6.0 * n_params * tokens


def mfu(n_params: float, tokens_per_s: float, gpus: int, peak_tflops: float) -> float:
    """Model FLOPs utilisation: useful model FLOPs per second over the cluster's peak."""
    return training_flops(n_params, tokens_per_s) / (gpus * peak_tflops * 1e12)


def training_days(n_params: float, tokens: float, gpus: int, peak_tflops: float, util: float) -> float:
    """Wall-clock days to train on `tokens` at a given utilisation."""
    return training_flops(n_params, tokens) / (gpus * peak_tflops * 1e12 * util) / 86_400


# ---------------------------------------------------------------- ZeRO stage choice
def choose_zero_stage(n_params: float, dp: int, gpu_gb: float, other_gb: float) -> str:
    """Smallest ZeRO stage whose model state plus `other_gb` fits; otherwise offload to CPU.

    Lower stages communicate less, so the smallest stage that fits is the one to use.
    """
    for stage in (0, 1, 2, 3):
        if n_params * model_state_bytes_per_param(stage, dp) / GB + other_gb <= gpu_gb:
            return f"stage {stage}"
    return "stage 3 + CPU offload"


# ---------------------------------------------------------------- 3D layouts
@dataclass(frozen=True)
class Model:
    layers: int
    hidden: int
    heads: int
    seq: int

    @property
    def params(self) -> float:
        """Transformer blocks only: about 12 * layers * hidden^2 (attention 4h^2, MLP 8h^2)."""
        return 12.0 * self.layers * self.hidden ** 2


@dataclass(frozen=True)
class Cluster:
    nodes: int
    gpus_per_node: int
    gpu_gb: float
    peak_tflops: float
    nvlink_gbs: float
    nic_gbs: float

    @property
    def gpus(self) -> int:
        return self.nodes * self.gpus_per_node


@dataclass(frozen=True)
class Layout:
    tp: int
    pp: int
    dp: int
    mem_gb: float
    fits: bool
    step_s: float
    parts: dict[str, float]


def _bw(group_span: int, cluster: Cluster) -> float:
    """Bandwidth of a group whose ranks span `group_span` consecutive GPUs (NVLink inside one node)."""
    return (cluster.nvlink_gbs if group_span <= cluster.gpus_per_node else cluster.nic_gbs) * GB


def evaluate_layout(m: Model, c: Cluster, tp: int, pp: int, global_batch: int, micro: int = 1,
                    zero_stage: int = 1, compute_util: float = 0.5) -> Layout | None:
    """Memory and step time of one (tp, pp, dp) layout, or None if the layout is not legal.

    Ranks are ordered tensor-parallel innermost, then data-parallel, then pipeline, as
    Megatron-LM does by default, so a TP group spans tp consecutive GPUs and a DP group spans
    tp * dp of them. Activations: about 34 * seq * micro * hidden bytes per layer, divided by
    tp (flash attention assumed, no recomputation). With 1F1B the first stage holds pp
    micro-batches of its layers / pp layers, so its activations do not shrink with pp.
    """
    if c.gpus % (tp * pp) or m.heads % tp or m.layers % pp:
        return None
    dp = c.gpus // (tp * pp)
    if global_batch % (micro * dp):
        return None
    n_micro = global_batch // (micro * dp)            # micro-batches per pipeline per step
    sbh = m.seq * micro * m.hidden

    state_gb = m.params / (tp * pp) * model_state_bytes_per_param(zero_stage, dp) / GB
    act_gb = 34 * sbh / tp * (m.layers / pp) * min(pp, n_micro) / GB
    mem = state_gb + act_gb

    compute = training_flops(m.params, global_batch * m.seq) / (c.gpus * c.peak_tflops * 1e12 * compute_util)
    bubble = compute * (pp - 1) / n_micro
    tp_comm = 0.0
    if tp > 1:                                         # 2 all-reduces forward, 2 backward, per layer
        tp_comm = 4 * (m.layers / pp) * n_micro * allreduce_time(2 * sbh, tp, _bw(tp, c))
    pp_comm = 0.0
    if pp > 1:                                         # activations forward, gradients back, per micro-batch
        pp_comm = 2 * n_micro * (2 * sbh / tp) / (c.nic_gbs * GB)
    dp_comm = 0.0
    if dp > 1:                                         # bf16 gradients of this rank's slice of the model
        dp_comm = allreduce_time(2 * m.params / (tp * pp), dp, _bw(tp * dp, c))
    parts = {"compute": compute, "bubble": bubble, "tp": tp_comm, "pp": pp_comm, "dp": dp_comm}
    return Layout(tp, pp, dp, mem, mem <= c.gpu_gb, sum(parts.values()), parts)


def plan_3d(m: Model, c: Cluster, global_batch: int, micro: int = 1, zero_stage: int = 1,
            compute_util: float = 0.5) -> list[Layout]:
    """Every legal layout, the ones that fit first, each group sorted by step time."""
    out = []
    for tp in (1, 2, 4, 8, 16):
        for pp in (1, 2, 4, 5, 8, 10, 16):
            lay = evaluate_layout(m, c, tp, pp, global_batch, micro, zero_stage, compute_util)
            if lay is not None:
                out.append(lay)
    return sorted(out, key=lambda l: (not l.fits, l.step_s))
