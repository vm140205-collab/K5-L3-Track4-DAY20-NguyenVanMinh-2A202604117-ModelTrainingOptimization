import pytest
import torch

from tools.digits_lab import test_once as evaluate_final, translate


def test_translation_does_not_wrap_ink_to_the_opposite_edge():
    images = torch.zeros(1, 1, 32, 32)
    images[0, 0, 0, 31] = 1
    images[0, 0, 6, 9] = 1
    expected = torch.zeros_like(images)
    expected[0, 0, 7, 10] = 1
    torch.testing.assert_close(translate(images, dy=1, dx=1), expected)


def test_existing_test_log_blocks_another_evaluation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log = tmp_path / 'runs' / 'TEST_LOG.txt'
    log.parent.mkdir()
    original = '2026-12-04 09:00:00  momentum_s0\n'
    log.write_text(original)

    with pytest.raises(SystemExit, match='Test already attempted'):
        evaluate_final()
    assert log.read_text() == original
