from config.default_config import DigitalTwinConfig


def test_default_rounds_and_clients() -> None:
    cfg = DigitalTwinConfig()
    cfg.validate()
    assert cfg.experiment.rounds == 100
    assert cfg.experiment.num_clients == 10
    assert cfg.data.data_path == "./datasets/road_multi_label.csv"
    assert cfg.evaluation.eval_every_round is True
    assert cfg.evaluation.checkpoint_every_round is True
