"""Comprobaciones de que los números del README se han copiado con coherencia (paso 7)."""
import pytest

from experiments.gpt_readme import CURVE_3000, CURVE_12000, FIELDS, GPT_3000, GPT_12000


def test_all_fields_present():
    for table in (GPT_3000, GPT_12000):
        assert set(table) == set(FIELDS) | {"Total"}


def test_bayes_is_the_same_in_both_runs():
    """Las dos ejecuciones se evaluaron en el mismo conjunto: Bayes debe coincidir."""
    for f in FIELDS + ["Total"]:
        assert GPT_3000[f][1] == GPT_12000[f][1]


def test_kl_is_nonnegative():
    for table in (GPT_3000, GPT_12000):
        assert all(table[f][2] >= 0 for f in table)


def test_curves_end_near_the_final_loss():
    """El último punto de cada curva (otro conjunto de evaluación) debe parecerse a la tabla."""
    assert CURVE_3000[3000] == pytest.approx(GPT_3000["Total"][0], abs=0.01)
    assert CURVE_12000[12000] == pytest.approx(GPT_12000["Total"][0], abs=0.01)