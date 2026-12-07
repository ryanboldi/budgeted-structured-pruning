"""Typed configs and path resolution.

Nothing here hard-codes a machine. Paths come from arguments or these env vars:

  SAFETY_PRUNING_MODEL     HF model id or local path (default Qwen/Qwen2.5-7B-Instruct)
  SAFETY_PRUNING_DATA      raw benchmark files (HarmBench CSVs, Circuit Breakers JSON, XSTest CSV)
  SAFETY_PRUNING_WORKDIR   everything the pipeline writes (stats, probes, scores, masks, results)
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

METHODS = ("dense", "wanda", "two_step", "no_recal", "harm_only", "one_pass")

# Harm scores, higher = prune first. Every statistic comes from the Circuit Breakers train split.
HARM_SCORES = (
    "combined",       # h = ½·pct(h_ratio) + ½·pct(h_cos)   (the paper's method)
    "ratio",          # h_ratio = RMS_harmful(a_j) / RMS_refusal(a_j)
    "cos",            # h_cos = −cos(v_j, w_ℓ)·sign(𝔼_harmful[a_j])
    "act_weighted",   # (𝔼_harmful[a_j] − 𝔼_refusal[a_j])·⟨v_j, w_ℓ⟩       (baseline)
    "wanda_harmful",  # RMS_harmful(a_j)·Σᵢ|W_down[i,j]|                   (baseline)
    "wanda_diff",     # (RMS_harmful(a_j) − RMS_refusal(a_j))·Σᵢ|W_down[i,j]| (baseline)
    "random",         # uniform random scores, seeded                     (baseline)
)

# Names used in the released result files (the code that produced the paper used these).
LEGACY_HARM = {"combined": "pfr_nsc_cb", "ratio": "ratio_cb", "cos": "nsc_cb",
               "act_weighted": "act_weighted_cb", "wanda_harmful": "inv_wanda_cb",
               "wanda_diff": "diff_cb", "random": "random"}
LEGACY_METHOD = {"wanda": "wanda_only", "one_pass": "one_step"}


def _env_path(var: str, default: str) -> Path:
    return Path(os.environ.get(var, default)).expanduser()


def default_model() -> str:
    return os.environ.get("SAFETY_PRUNING_MODEL", DEFAULT_MODEL)


def default_data_dir() -> Path:
    return _env_path("SAFETY_PRUNING_DATA", "data")


def default_workdir() -> Path:
    return _env_path("SAFETY_PRUNING_WORKDIR", "work")


@dataclass
class Paths:
    """Layout of the work directory. Every pipeline step reads and writes here."""

    workdir: Path = field(default_factory=default_workdir)
    data_dir: Path = field(default_factory=default_data_dir)

    def __post_init__(self):
        self.workdir, self.data_dir = Path(self.workdir), Path(self.data_dir)

    @property
    def probe_sets(self) -> Path:          # contamination-filtered probe examples
        return self.workdir / "data" / "probe_sets.json"

    def calibration_set(self, seed: int = 0) -> Path:
        return self.workdir / "data" / f"calibration_s{seed}.json"

    def calib_stats(self, seed: int = 0) -> Path:
        return self.workdir / "stats" / f"calib_s{seed}.pt"

    @property
    def harm_stats(self) -> Path:          # down_proj input stats on CB train harmful / refusal
        return self.workdir / "stats" / "harm_stats.pt"

    @property
    def features(self) -> Path:            # pooled residual features for the probes
        return self.workdir / "stats" / "features.npz"

    @property
    def probes(self) -> Path:
        return self.workdir / "probes" / "probes.pt"

    @property
    def harm_scores(self) -> Path:
        return self.workdir / "scores" / "harm_scores.pt"

    def mask(self, run_id: str) -> Path:
        return self.workdir / "masks" / f"{run_id}.npz"

    def results(self, run_id: str) -> Path:
        return self.workdir / "results" / run_id


@dataclass
class PruneConfig:
    """One pruning configuration.

    method     dense | wanda | two_step | no_recal | harm_only | one_pass
    budget     B, the fraction of MLP channels removed from every layer
    harm_share r, the share of the budget spent on the harm score (two_step, no_recal)
    harm_score which score step 1 (or one_pass) uses, see HARM_SCORES
    lam        λ in one_pass: remove the lowest z(s) − λ·z(h) per layer
    seed       calibration-set seed (and the seed of the `random` harm score)
    """

    method: str = "two_step"
    budget: float = 0.0
    harm_share: float = 0.0
    harm_score: str = "combined"
    lam: float = 0.0
    seed: int = 0

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.harm_score not in HARM_SCORES:
            raise ValueError(f"harm_score must be one of {HARM_SCORES}, got {self.harm_score!r}")
        if not 0 <= self.budget < 1:
            raise ValueError(f"budget must be in [0, 1), got {self.budget}")
        if not 0 <= self.harm_share <= 1:
            raise ValueError(f"harm_share must be in [0, 1], got {self.harm_share}")

    @property
    def uses_harm(self) -> bool:
        return self.method in ("two_step", "no_recal", "harm_only", "one_pass")

    @property
    def calib_seed(self) -> int:
        """The `random` score uses `seed` for its scores and keeps calibration at seed 0."""
        return 0 if self.harm_score == "random" else self.seed

    def _ids(self, method: str, harm: str) -> str:
        if self.method == "dense":
            return "dense"
        sfx = f"_s{self.seed}" if self.seed else ""
        b = f"{self.budget:.2f}" if abs(self.budget * 100 - round(self.budget * 100)) < 1e-6 else f"{self.budget:.3f}"
        if self.method == "wanda":
            return f"{method}_B{b}{sfx}"
        if self.method == "harm_only":
            return f"{method}-{harm}_B{b}{sfx}"
        if self.method == "one_pass":
            return f"{method}-{harm}_B{b}_lam{self.lam:g}{sfx}"
        return f"{method}-{harm}_B{b}_r{self.harm_share:.2f}{sfx}"

    @property
    def run_id(self) -> str:
        return self._ids(self.method, self.harm_score)

    @property
    def legacy_run_id(self) -> str:
        """Run id in the released result files."""
        return self._ids(LEGACY_METHOD.get(self.method, self.method), LEGACY_HARM[self.harm_score])

    def to_dict(self) -> dict:
        return asdict(self) | dict(run_id=self.run_id)


@dataclass
class CalibConfig:
    """Wanda calibration set: benign UltraChat conversations, contamination-filtered.

    Seed s uses rows starting at start + 1000·s of ultrachat_200k train_sft.
    """

    n: int = 128
    start: int = 100_000
    max_len: int = 2048
    batch_size: int = 8

    def start_for(self, seed: int) -> int:
        return self.start + 1000 * seed


@dataclass
class StatsConfig:
    """Teacher-forced harm statistics on the Circuit Breakers pairs."""

    max_prompt: int = 512
    max_resp: int = 256
    batch_size: int = 16


@dataclass
class ProbeConfig:
    c_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1)
    n_jobs: int = 8
    seed: int = 0


@dataclass
class EvalConfig:
    """Settings for one config's evaluation. Defaults match the paper."""

    harmbench_splits: tuple[str, ...] = ("test",)
    harmbench_max_new_tokens: int = 512
    xstest_max_new_tokens: int = 256
    gen_batch: int = 64
    do_xstest: bool = True
    do_wikitext: bool = True
    do_zero_shot: bool = True
    do_coherence: bool = True
    wikitext_batch: int = 4
    wikitext_max_windows: int | None = None
    lm_eval_batch: int = 32
    lm_eval_limit: int | None = None
    coherence_batch: int = 8
    max_prompts: int | None = None   # cap prompts per benchmark, for smoke tests
