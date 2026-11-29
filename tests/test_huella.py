"""La copia del mundo debe seguir siendo idéntica a la del repositorio del GPT."""
from tools.huella import fingerprint


def test_names_of_seed_0():
    assert fingerprint("alcove")["nombres"] == [
        ((0, 0), "RUD"), ((0, 1), "KAV"), ((1, 0), "MIP"), ((1, 1), "ZET")]