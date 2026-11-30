"""Paso 7: ALCOVE frente al GPT (resultados del README) y frente a Bayes.

    python -m experiments.compare_gpt
"""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alcove.bayes import field_losses
from alcove.config import AlcoveConfig, DataConfig
from alcove.dataset import get_batch, split_objects
from alcove.records import build_record_tokenizer
from alcove.train import make_eval_sets, train_alcove
from alcove.world import World
from experiments.compare_bayes import compare
from experiments.gpt_readme import CURVE_3000, CURVE_12000, FIELDS, GPT_3000, GPT_12000

COLORS = {"GPT 3.000": "#f47230", "GPT 12.000": "#f2a600", "ALCOVE 3.000": "#257de0"}


def pooled(results, key):
    """Media de 'key' sobre todos los ejemplos de todos los campos (como la pérdida total)."""
    n = sum(r["n"] for r in results.values())
    return sum(r[key] * r["n"] for r in results.values()) / n


def pooled_bayes_loss(world, tok, x, y):
    """Pérdida total de Bayes en un lote, ponderando cada campo por su nº de ejemplos."""
    losses = field_losses(world, tok, x, y)
    counts = {f: 0 for f in losses}
    for b in range(len(x)):
        tokens = tok.decode(x[b].tolist())
        for t in range(len(tokens) - 1):
            if tokens[t] in counts and y[b, t].item() != -100:
                counts[tokens[t]] += 1
    return sum(losses[f] * counts[f] for f in losses) / sum(counts.values())


if __name__ == "__main__":
    data_cfg, cfg = DataConfig(), AlcoveConfig()
    print("Entrenando ALCOVE (3.000 pasos)...")
    model, history = train_alcove(data_cfg, cfg, verbose=False)

    world = World(seed=data_cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    train_objs, test_objs = split_objects(world, data_cfg)

    # Comparación campo a campo, en el conjunto de prueba del paso 5.
    rng = random.Random(20_000)
    get_batch(world, train_objs, tok, data_cfg, 2000, rng)       # mismo orden que en el paso 5
    x_te, y_te = get_batch(world, test_objs, tok, data_cfg, 2000, rng)
    alcove = compare(model, world, tok, x_te, y_te)
    alcove["Total"] = {"alcove": pooled(alcove, "alcove"), "bayes": pooled(alcove, "bayes"),
                       "kl": pooled(alcove, "kl")}

    print("\nKL(Bayes || modelo) en objetos de prueba (0 = óptimo)")
    print(f"  {'campo':>5}  {'GPT 3.000':>10}  {'GPT 12.000':>10}  {'ALCOVE 3.000':>12}   {'GPT / ALCOVE':>12}")
    for f in FIELDS + ["Total"]:
        g3, g12, a = GPT_3000[f][2], GPT_12000[f][2], alcove[f]["kl"]
        print(f"  {f:>5}  {g3:10.4f}  {g12:10.4f}  {a:12.4f}   {g3 / a:11.1f}x")

    print("\nExceso de pérdida sobre Bayes (cada modelo en su propio conjunto de prueba)")
    print(f"  {'campo':>5}  {'GPT 3.000':>10}  {'GPT 12.000':>10}  {'ALCOVE 3.000':>12}")
    for f in FIELDS + ["Total"]:
        e3 = GPT_3000[f][0] - GPT_3000[f][1]
        e12 = GPT_12000[f][0] - GPT_12000[f][1]
        ea = alcove[f]["alcove"] - alcove[f]["bayes"]
        print(f"  {f:>5}  {e3:+10.3f}  {e12:+10.3f}  {ea:+12.3f}")

    # Figura: (a) exceso total sobre Bayes durante el entrenamiento; (b) KL por campo.
    _, (x_ev, y_ev) = make_eval_sets(world, train_objs, test_objs, tok, data_cfg, cfg)
    bayes_alcove = pooled_bayes_loss(world, tok, x_ev, y_ev)     # Bayes en el conjunto de train_alcove
    bayes_gpt = GPT_3000["Total"][1]                             # Bayes del README

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
    for label, curve in (("GPT 3.000", CURVE_3000), ("GPT 12.000", CURVE_12000)):
        steps = [s for s in curve if s > 0]                      # el paso 0 del GPT (3,08) no cabe
        ax1.plot(steps, [curve[s] - bayes_gpt for s in steps], marker="o", ms=5, lw=2,
                 color=COLORS[label], label=label)
    steps = [h["step"] for h in history if h["step"] > 0]
    ax1.plot(steps, [h["test"] - bayes_alcove for h in history if h["step"] > 0], marker="o",
             ms=5, lw=2, color=COLORS["ALCOVE 3.000"], label="ALCOVE")
    ax1.axhline(0, color="#7a7a7a", lw=1.5, ls="--", label="Bayes (óptimo)")
    ax1.set_xscale("log")
    ax1.set_xlabel("paso (escala log)")
    ax1.set_ylabel("exceso de pérdida total sobre Bayes (nats)")
    ax1.set_title("(a) Distancia al óptimo durante el entrenamiento", fontsize=11, loc="left")
    ax1.legend(frameon=False)

    for i, f in enumerate(FIELDS):
        for label, value in (("GPT 3.000", GPT_3000[f][2]), ("GPT 12.000", GPT_12000[f][2]),
                             ("ALCOVE 3.000", alcove[f]["kl"])):
            ax2.scatter(value, i, s=60, color=COLORS[label], label=label if i == 0 else None,
                        edgecolor="white", linewidth=1.5, zorder=3)
    ax2.set_yticks(range(len(FIELDS)), FIELDS)
    ax2.invert_yaxis()
    ax2.set_xscale("log")
    ax2.set_xlabel("KL(Bayes ‖ modelo) en prueba (escala log)")
    ax2.set_title("(b) Distancia al óptimo por campo", fontsize=11, loc="left")
    ax2.legend(frameon=False, loc="upper right")
    for ax in (ax1, ax2):
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    Path("runs").mkdir(exist_ok=True)
    fig.savefig("runs/alcove_vs_gpt.png", dpi=150)
    Path("runs/alcove_vs_gpt.json").write_text(json.dumps(alcove, indent=1))
    print("\nFigura guardada en runs/alcove_vs_gpt.png")