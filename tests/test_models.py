import pytest
import torch

from waste_cls import models as M

KEYS = ["resnet50", "densenet121", "mobilenetv2", "efficientnetb0", "convnext_tiny", "vgg16"]


@pytest.mark.parametrize("key", KEYS)
def test_pretrained_factory(cfg, key):
    import timm

    m = cfg["models"][key]
    assert f"{m['timm_name']}.{m['pretrained_tag']}" in timm.list_pretrained(m["timm_name"] + "*")
    model = M.build_pretrained(cfg, key, pretrained=False)
    assert model.get_classifier().out_features == 10
    M.freeze_backbone(model)
    p = M.count_params(model)
    assert p["trainable"] == sum(x.numel() for x in M.classifier_params(model)) < p["total"]
    M.set_train_mode(model, frozen_backbone=True)
    assert all(not b.training for b in model.modules() if isinstance(b, torch.nn.modules.batchnorm._BatchNorm))
    M.unfreeze_all(model)
    assert M.count_params(model)["trainable"] == p["total"]
    M.target_layer(model, m["gradcam_layer"])          # exists
    out = model.eval()(torch.randn(1, 3, 224, 224))
    assert out.shape == (1, 10)


def test_frozen_backbone_gets_no_update(cfg):
    model = M.build_pretrained(cfg, "mobilenetv2", pretrained=False)
    M.freeze_backbone(model)
    before = model.conv_stem.weight.clone()
    head_before = model.get_classifier().weight.clone()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    M.set_train_mode(model, True)
    loss = model(torch.randn(4, 3, 64, 64)).sum()
    loss.backward()
    opt.step()
    assert torch.equal(before, model.conv_stem.weight)
    assert not torch.equal(head_before, model.get_classifier().weight)


@pytest.mark.parametrize("key,size", [("mlp", 64), ("custom_cnn", 224)])
def test_baselines(cfg, key, size):
    b = M.build_baseline(cfg, key)
    assert b.eval()(torch.randn(2, 3, size, size)).shape == (2, 10)
    if key == "custom_cnn":
        M.target_layer(b, M.BASELINE_GRADCAM_LAYER[key])


def test_weights_roundtrip(cfg, tmp_path):
    m = M.build_baseline(cfg, "custom_cnn")
    torch.save(m.state_dict(), tmp_path / "w.pt")
    m2 = M.load_weights(M.build_baseline(cfg, "custom_cnn"), tmp_path / "w.pt")
    for a, b in zip(m.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)
