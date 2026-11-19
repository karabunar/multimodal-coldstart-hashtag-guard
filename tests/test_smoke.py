from microlens_robustness.config import load_config


def test_load_config_has_required_keys():
    cfg = load_config("configs/default.yaml")
    for k in ["paths", "seed", "cold_frac", "modalities", "dim", "epochs", "lr", "batch_size",
              "rho", "ks", "tau_pct", "temp", "policy", "bootstrap_n", "train_seeds"]:
        assert k in cfg
    assert cfg["cold_frac"] == 0.2
