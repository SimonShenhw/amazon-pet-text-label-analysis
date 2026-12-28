"""Training and inference logic with a fake model. Needs the Donut environment; skipped elsewhere."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")

from src.stage2_donut import infer_lora, train_lora


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(decoder_start_token_id=1)
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.print_trainable_parameters = Mock()
        self.save_pretrained = Mock()

    def forward(self, **kwargs):
        return SimpleNamespace(loss=self.weight * 1)


@pytest.fixture
def model(monkeypatch):
    model = TinyModel()
    tok = Mock(pad_token_id=0, eos_token_id=2)
    tok.return_value.input_ids = torch.tensor([[1]])
    processor = Mock(tokenizer=tok)
    processor.return_value.pixel_values = torch.ones(1, 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(infer_lora.DonutProcessor, "from_pretrained", Mock(return_value=processor))
    monkeypatch.setattr(infer_lora.VisionEncoderDecoderModel, "from_pretrained", Mock(return_value=model))
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", Mock(return_value=model))
    monkeypatch.setattr(peft, "get_peft_model", Mock(return_value=model))
    return model, tok


@pytest.fixture
def training(tmp_path, model, monkeypatch):
    path = tmp_path / "train.png"
    Image.new("RGB", (2, 2)).save(path)
    monkeypatch.setattr(sys, "argv", ["train"])
    monkeypatch.setattr(train_lora, "OUT_DIR", tmp_path)
    monkeypatch.setattr(train_lora, "load_split",
                        lambda split: [(path, "{}")] * (431 if split == "train" else 1))
    monkeypatch.setattr(torch.optim, "AdamW", Mock())
    monkeypatch.setattr(torch, "load", Mock())
    monkeypatch.setattr(torch, "save", Mock())
    return model[0]


@pytest.mark.parametrize("step", [648, 700])
def test_finished_checkpoint(training, tmp_path, capsys, step):
    ck = tmp_path / f"checkpoint-{step}"
    ck.mkdir()
    (ck / "trainer_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        train_lora.main()
    assert exc.value.code not in (None, 0)
    message = str(exc.value)
    assert str(ck) in message and f"step {step}" in message
    assert "--epochs" in message and "move" in message.lower()
    assert "DONE" not in capsys.readouterr().out
    training.save_pretrained.assert_not_called()
    torch.save.assert_not_called()


def test_epoch_loss_logs(training, capsys):
    train_lora.main()
    log = capsys.readouterr().out
    for step in (25, 225, 250, 450):
        assert f"step {step}: loss 2.0000" in log
    assert torch.optim.AdamW.return_value.step.call_count == 162


def test_parse_rates_and_real_modes(model, tmp_path, monkeypatch):
    base, tok = model
    gt = dict(brand="Dog", product_type="Soap", claims=["PURE"], net_weight="8 oz")
    raw = json.dumps({"gt_parse": gt})
    samples = [raw, raw[:-1], '{"brand":"Dog", bad}', 'prefix ' + raw,
               '"brand" "Dog"', '???']
    base.generate = Mock(return_value=[[1]])
    tok.decode.side_effect = samples * 2
    monkeypatch.setattr(infer_lora, "latest_adapter", lambda: tmp_path)
    monkeypatch.setattr(infer_lora, "VAL_DIR", tmp_path)
    monkeypatch.setattr(infer_lora, "REAL_DIR", tmp_path)
    monkeypatch.setattr(infer_lora, "OUT_METRICS", tmp_path / "metrics.json")
    monkeypatch.setattr(infer_lora, "OUT_REAL", tmp_path / "real.json")
    rows = []
    for i in range(len(samples)):
        name = f"product_{i}.png"
        Image.new("RGB", (2, 2)).save(tmp_path / name)
        rows.append(json.dumps({"file_name": name, "ground_truth": raw}))
    (tmp_path / "metadata.jsonl").write_text("\n".join(rows), encoding="utf-8")
    infer_lora.main()
    metrics = json.loads(infer_lora.OUT_METRICS.read_text(encoding="utf-8"))
    assert metrics["strict_json_rate"] == 0.1667
    assert metrics["recovered_rate"] == 0.8333
    assert metrics["brand_acc"] == 1.0
    assert metrics["product_type_acc"] == metrics["claims_f1"] == 0.6
    assert metrics["repaired_json_count"] == 3
    assert metrics["repaired_json_rate"] == 0.5
    real = json.loads(infer_lora.OUT_REAL.read_text(encoding="utf-8"))
    assert [row["_parse"] for row in real.values()] == [
        "strict", "repaired", "repaired", "repaired", "lenient", "failed"]
