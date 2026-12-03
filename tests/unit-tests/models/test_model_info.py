from mlonmcu.models.model_info import RelayModelInfo


def test_relay_model_info_input_name_with_slashes():
    model = RelayModelInfo(
        "def @main(%v/layer3/conv1/Conv_output_0_quantized: Tensor[(1, 64, 8, 8), uint8]) "
        "-> Tensor[(1, 64, 8, 8), uint8] {"
    )

    assert model.in_tensors[0].name == "v/layer3/conv1/Conv_output_0_quantized"
    assert model.in_tensors[0].shape == (1, 64, 8, 8)
    assert model.in_tensors[0].dtype == "uint8"
