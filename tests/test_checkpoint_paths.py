from checkpointing import CheckpointManager


def test_server_checkpoint_path(tmp_path) -> None:
    manager = CheckpointManager(tmp_path)
    assert manager.server_checkpoint_path(10, 55) == tmp_path / "checkpoints" / "clients_10" / "round_055_server.pt"
