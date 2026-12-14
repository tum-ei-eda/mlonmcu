"""Numerical coverage of the conversion feature and portable internal rewrites."""

from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from mlonmcu.artifact import Artifact, ArtifactFormat
from mlonmcu.feature.features import get_available_features
from mlonmcu.models.model import Model
from mlonmcu.session.model_stages import ConvertStage
from mlonmcu.session.onnx_layout import optimize_layouts
from mlonmcu.session.run import Run, RunInitializer
from mlonmcu.session.stage import StageContext, Pipeline, stage_key


def model(nodes, inputs, outputs, initializers=()):
    onnx = pytest.importorskip("onnx")
    graph = onnx.helper.make_graph(nodes, "layout-test", inputs, outputs, initializers)
    result = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 15)])
    result.ir_version = 8
    onnx.checker.check_model(result)
    return result


def tensor(name, shape, dtype=None):
    onnx = pytest.importorskip("onnx")
    return onnx.helper.make_tensor_value_info(name, dtype or onnx.TensorProto.FLOAT, shape)


def check(tmp_path, original, feeds):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    source, output = tmp_path / "source.onnx", tmp_path / "optimized.onnx"
    onnx.save(original, source)
    before = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, feeds)
    metrics = ConvertStage().transform(source, output, {"optimize_layouts": True})
    optimized = onnx.load(output)
    after = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"]).run(None, feeds)
    assert [value.SerializeToString() for value in optimized.graph.input] == [
        value.SerializeToString() for value in original.graph.input
    ]
    assert [value.SerializeToString() for value in optimized.graph.output] == [
        value.SerializeToString() for value in original.graph.output
    ]
    for actual, expected in zip(after, before):
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    assert metrics["Layout transposes after"] <= metrics["Layout transposes before"]
    # Normalization reaches a fixed point, including graph-output aliases.
    first = output.read_bytes()
    second = optimize_layouts(output)
    assert output.read_bytes() == first
    assert second["Layout transposes before"] == second["Layout transposes after"]
    return optimized, metrics


@pytest.mark.parametrize("pointwise", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "int8"])
def test_internal_inverse_transposes_and_pointwise(tmp_path, pointwise, dtype):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    shape = [1, 3, 4, 5]
    x = np.arange(60).reshape(shape).astype(dtype) - 30
    type_id = onnx.TensorProto.FLOAT if dtype == "float32" else onnx.TensorProto.INT8
    nodes = [h.make_node("Transpose", ["x"], ["a"], perm=[0, 2, 3, 1])]
    if pointwise:
        nodes += [h.make_node("Neg", ["a"], ["b"]), h.make_node("Abs", ["b"], ["c"])]
    nodes += [h.make_node("Transpose", ["c" if pointwise else "a"], ["y"], perm=[0, 3, 1, 2])]
    result, metrics = check(
        tmp_path, model(nodes, [tensor("x", shape, type_id)], [tensor("y", shape, type_id)]), {"x": x}
    )
    assert metrics["Layout transposes after"] == 0
    if pointwise:
        assert metrics["Layout pointwise_chains_normalized"] == 1
    assert not any(n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in result.graph.node)


@pytest.mark.parametrize("implicit", [False, True])
def test_composed_nonidentity_and_default_permutation(tmp_path, implicit):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    first, second = [2, 1, 0], [1, 0, 2]
    n1 = h.make_node("Transpose", ["x"], ["a"], **({} if implicit else {"perm": first}))
    n2 = h.make_node("Transpose", ["a"], ["y"], perm=second)
    shape = x.transpose(first).transpose(second).shape
    _, metrics = check(tmp_path, model([n1, n2], [tensor("x", x.shape)], [tensor("y", shape)]), {"x": x})
    assert metrics["Layout transposes after"] == 1


def test_shared_transpose_and_exported_intermediate_are_preserved(tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    x = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
    nodes = [
        h.make_node("Transpose", ["x"], ["a"], perm=[0, 3, 1, 2]),
        h.make_node("Transpose", ["a"], ["y"], perm=[0, 2, 3, 1]),
        h.make_node("Neg", ["a"], ["z"]),
    ]
    outputs = [tensor("a", [1, 4, 2, 3]), tensor("y", x.shape), tensor("z", [1, 4, 2, 3])]
    _, metrics = check(tmp_path, model(nodes, [tensor("x", x.shape)], outputs), {"x": x})
    assert metrics["Layout transposes after"] == 1


@pytest.mark.parametrize("trans_a,trans_b", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_gemm_operand_layout_is_normalized(tmp_path, trans_a, trans_b):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    a_shape = (2, 3) if trans_a else (3, 2)
    b_shape = (3, 4) if trans_b else (4, 3)
    feeds = {
        "a": np.arange(6, dtype=np.float32).reshape(a_shape),
        "b": np.arange(12, dtype=np.float32).reshape(b_shape),
    }
    nodes = [
        h.make_node("Transpose", ["a"], ["at"], perm=[1, 0]),
        h.make_node("Transpose", ["b"], ["bt"], perm=[1, 0]),
        h.make_node("Gemm", ["at", "bt"], ["y"], transA=trans_a, transB=trans_b),
    ]
    result, metrics = check(
        tmp_path, model(nodes, [tensor(k, v.shape) for k, v in feeds.items()], [tensor("y", [2, 4])]), feeds
    )
    assert metrics["Layout gemm_transposes_folded"] == 2
    gemm = next(n for n in result.graph.node if n.op_type == "Gemm")
    assert {a.name: a.i for a in gemm.attribute} == {"transA": 1 - trans_a, "transB": 1 - trans_b}
    assert metrics["Layout transposes after"] == 0


def test_conv_weight_layout_is_folded_without_custom_operators(tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    w = np.arange(8, dtype=np.float32).reshape(2, 2, 2, 1) / 10
    x = np.arange(9, dtype=np.float32).reshape(1, 1, 3, 3)
    nodes = [
        h.make_node("Transpose", ["w"], ["kernel"], perm=[0, 3, 1, 2]),
        h.make_node("Conv", ["x", "kernel"], ["y"]),
    ]
    result, metrics = check(
        tmp_path,
        model(nodes, [tensor("x", x.shape)], [tensor("y", [1, 2, 2, 2])], [onnx.numpy_helper.from_array(w, "w")]),
        {"x": x},
    )
    assert metrics["Layout constant_transposes_folded"] == 1
    assert [n.op_type for n in result.graph.node] == ["Conv"]
    assert all(n.domain in ("", "ai.onnx") for n in result.graph.node)
    assert len(result.graph.initializer) == 1
    np.testing.assert_array_equal(onnx.numpy_helper.to_array(result.graph.initializer[0]), w.transpose(0, 3, 1, 2))


def test_overridable_initializer_is_not_constant_folded(tmp_path):
    onnx = pytest.importorskip("onnx")
    weight = np.arange(6, dtype=np.float32).reshape(2, 3)
    original = model(
        [onnx.helper.make_node("Transpose", ["w"], ["y"], perm=[1, 0])],
        [tensor("w", [2, 3])],
        [tensor("y", [3, 2])],
        [onnx.numpy_helper.from_array(weight, "w")],
    )
    _, metrics = check(tmp_path, original, {"w": weight + 100})
    assert metrics["Layout transposes after"] == 1


def test_symbolic_boundary_shape_is_preserved(tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    nodes = [
        h.make_node("Transpose", ["x"], ["a"], perm=[0, 2, 3, 1]),
        h.make_node("Transpose", ["a"], ["y"], perm=[0, 3, 1, 2]),
    ]
    check(
        tmp_path,
        model(nodes, [tensor("x", ["B", 3, "H", "W"])], [tensor("y", ["B", 3, "H", "W"])]),
        {"x": np.ones((2, 3, 4, 5), np.float32)},
    )


def test_nested_graph_capture_is_not_removed(tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    shape = [1, 2, 3, 4]
    permuted = [1, 4, 2, 3]
    branch = h.make_graph([h.make_node("Neg", ["capture"], ["branch_y"])], "branch", [], [tensor("branch_y", permuted)])
    nodes = [
        h.make_node("Transpose", ["x"], ["capture"], perm=[0, 3, 1, 2]),
        h.make_node("Transpose", ["capture"], ["y"], perm=[0, 2, 3, 1]),
        h.make_node("If", ["cond"], ["z"], then_branch=branch, else_branch=branch),
    ]
    check(
        tmp_path,
        model(
            nodes,
            [tensor("x", shape), tensor("cond", [], onnx.TensorProto.BOOL)],
            [tensor("y", shape), tensor("z", permuted)],
        ),
        {"x": np.ones(shape, np.float32), "cond": np.array(True)},
    )


def test_convert_feature_pipeline_and_roundtrip(tmp_path):
    cls = get_available_features()["convert_model"]
    feature = cls(config={"convert_model.output_format": "onnx", "convert_model.optimize_layouts": "true"})
    run = Run(features=[feature])
    specs = run.pipeline.specs
    assert specs[stage_key("convert_model_load")]["uses"] == "convert"
    assert specs[stage_key("convert_model_load")]["config"]["optimize_layouts"] is True
    assert not any(spec["uses"] == "quantize" for spec in specs.values())
    assert specs[stage_key("tune")]["inputs"]["model"] == "convert_model_load.model"
    assert specs[stage_key("build")]["inputs"]["model"] == "convert_model_load.model"
    original = run.pipeline.serialize()
    run.add_features([feature])
    assert run.pipeline.serialize() == original
    import yaml

    file = tmp_path / "initializer.yml"
    file.write_text(yaml.safe_dump({"runs": [{"pipeline": original, "feature_names": ["convert_model"]}]}))
    restored = RunInitializer.from_file(file)[0]
    assert Run(features=[feature], pipeline=restored.pipeline.serialize()).pipeline.serialize() == original
    assert Run(features=[cls(config={"convert_model.enabled": False})]).pipeline.serialize() == Pipeline().serialize()
    explicit = Run(
        features=[feature],
        pipeline=[
            "load",
            {"id": "manual", "uses": "convert", "inputs": {"model": "load.model"}},
            {"id": "build", "inputs": {"model": "manual.model"}},
        ],
    )
    assert explicit.pipeline.specs[stage_key("build")]["inputs"]["model"] == "manual.model"
    for name in ("quant_onnx", "quant_tflite"):
        with pytest.raises(ValueError, match="mutually exclusive"):
            Run(features=[feature, get_available_features()[name]()])


@pytest.mark.parametrize(
    "options,suffix",
    [({"optimize_layouts": "true"}, "onnx"), ({"optimize_layouts": True, "output_format": "tflite"}, "tflite")],
)
def test_optimizer_configuration_fails_closed(tmp_path, options, suffix):
    ctx = StageContext(
        None,
        {"id": "convert", "uses": "convert", "config": options},
        {"model": {"default": [Artifact(f"model.{suffix}", raw=b"x", fmt=ArtifactFormat.RAW)]}},
        tmp_path,
    )
    with pytest.raises(ValueError):
        ConvertStage().validate(ctx)


def test_conversion_feature_delivers_float_optimized_model_to_build(tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    shape = [1, 2, 3, 4]
    nodes = [
        h.make_node("Transpose", ["x"], ["a"], perm=[0, 3, 1, 2]),
        h.make_node("Relu", ["a"], ["b"]),
        h.make_node("Transpose", ["b"], ["y"], perm=[0, 2, 3, 1]),
    ]
    source = tmp_path / "source.onnx"
    onnx.save(model(nodes, [tensor("x", shape)], [tensor("y", shape)]), source)
    frontend = SimpleNamespace(
        name="test",
        config={},
        DEFAULTS={},
        generate_artifacts=lambda model: [
            Artifact("source.onnx", path=source, fmt=ArtifactFormat.PATH, flags=["model"])
        ],
        process_metadata=lambda model, cfg: [],
    )
    built = []
    backend = SimpleNamespace(
        name="test",
        config={},
        DEFAULTS={},
        needs_target=False,
        supported_formats=["onnx"],
        reconfigure=lambda: None,
        load_model=lambda model, **kwargs: built.append(onnx.load(model)),
        generate_artifacts=lambda: [],
    )
    feature = get_available_features()["convert_model"](
        config={"convert_model.output_format": "onnx", "convert_model.optimize_layouts": True}
    )
    run = Run(
        features=[feature],
        model=Model("source", [source]),
        frontends=[frontend],
        backend=backend,
        framework=SimpleNamespace(name="test", config={}, DEFAULTS={}),
        pipeline=["load", "build"],
    )
    run.dir = tmp_path / "run"
    run.dir.mkdir()
    run.process(until="done")
    assert not run.failing, run.reason
    assert len(built) == 1 and built[0].graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert [node.op_type for node in built[0].graph.node] == ["Relu"]
    assert run.sub_parents[(stage_key("build"), "default")] == (stage_key("convert_model_load"), "default")
    assert run.get_report().df["Layout transposes after"].iloc[0] == 0


def test_axis_dependent_operation_is_not_commuted(tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    shape = [1, 2, 3, 4]
    nodes = [
        h.make_node("Transpose", ["x"], ["a"], perm=[0, 3, 1, 2]),
        h.make_node("Softmax", ["a"], ["b"], axis=1),
        h.make_node("Transpose", ["b"], ["y"], perm=[0, 2, 3, 1]),
    ]
    _, metrics = check(
        tmp_path,
        model(nodes, [tensor("x", shape)], [tensor("y", shape)]),
        {"x": np.arange(24, dtype=np.float32).reshape(shape) / 10},
    )
    assert metrics["Layout transposes after"] == 2
    assert metrics["Layout pointwise_chains_normalized"] == 0


def test_per_axis_quantization_is_not_commuted(tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    shape = [1, 2, 3, 4]
    initializers = [
        onnx.numpy_helper.from_array(np.array([0.01, 0.02, 0.03, 0.04], np.float32), "scale"),
        onnx.numpy_helper.from_array(np.zeros(4, np.uint8), "zero"),
    ]
    nodes = [
        h.make_node("Transpose", ["x"], ["a"], perm=[0, 3, 1, 2]),
        h.make_node("QuantizeLinear", ["a", "scale", "zero"], ["q"], axis=1),
        h.make_node("DequantizeLinear", ["q", "scale", "zero"], ["b"], axis=1),
        h.make_node("Transpose", ["b"], ["y"], perm=[0, 2, 3, 1]),
    ]
    _, metrics = check(
        tmp_path,
        model(nodes, [tensor("x", shape)], [tensor("y", shape)], initializers),
        {"x": np.arange(24, dtype=np.float32).reshape(shape) / 10},
    )
    assert metrics["Layout transposes after"] == 2


def test_tflite_conv_float_layout_and_internal_optimization(tmp_path):
    tf = pytest.importorskip("tensorflow")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("tf2onnx")

    class Network(tf.Module):
        @tf.function(input_signature=[tf.TensorSpec([1, 5, 7, 2], tf.float32, name="x")])
        def predict(self, x):
            weights = tf.constant(np.arange(72, dtype=np.float32).reshape(3, 3, 2, 4) / 100 - 0.3)
            return tf.nn.relu(
                tf.nn.conv2d(x, weights, strides=1, padding="VALID") + tf.constant([0.1, -0.2, 0.3, -0.4])
            )

    net = Network()
    converter = tf.lite.TFLiteConverter.from_concrete_functions([net.predict.get_concrete_function()], net)
    source = tmp_path / "source.tflite"
    source.write_bytes(converter.convert())
    interpreter = tf.lite.Interpreter(model_path=str(source))
    interpreter.allocate_tensors()
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    output = tmp_path / "converted.onnx"
    metrics = ConvertStage().transform(
        source,
        output,
        {
            "input_layouts": {input_info["name"]: ["NHWC", "NCHW"]},
            "output_layouts": {output_info["name"]: ["NHWC", "NCHW"]},
            "optimize_layouts": True,
        },
    )
    assert metrics["Layout transposes before"] >= 4
    assert metrics["Layout transposes after"] == 0
    converted = onnx.load(output)
    assert any(node.op_type == "Conv" for node in converted.graph.node)
    assert all(node.domain in ("", "ai.onnx") for node in converted.graph.node)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    for seed in range(3):
        x = np.random.default_rng(seed).uniform(-1, 1, (1, 5, 7, 2)).astype(np.float32)
        interpreter.set_tensor(input_info["index"], x)
        interpreter.invoke()
        expected = interpreter.get_tensor(output_info["index"])
        actual = session.run(None, {input_info["name"]: x.transpose(0, 3, 1, 2)})[0]
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected.transpose(0, 3, 1, 2), rtol=1e-5, atol=1e-6)


def test_feature_cli_dictionaries_and_internal_optimizer_option():
    from mlonmcu.cli.helper.parse import parse_vars

    cfg = parse_vars(
        [
            "convert_model.output_format=onnx",
            "convert_model.optimize_layouts=true",
            'convert_model.input_layouts={"x": ["NHWC", "NCHW"]}',
        ]
    )
    run = Run(features=[get_available_features()["convert_model"](config=cfg)], pipeline=["load", "build"])
    config = run.pipeline.specs[stage_key("convert_model_load")]["config"]
    assert config["optimize_layouts"] is True
    assert config["input_layouts"] == {"x": ["NHWC", "NCHW"]}
    quant = Run(features=[get_available_features()["quant_onnx"](config={"quant_onnx.optimize_layouts": "true"})])
    assert quant.pipeline.specs[stage_key("quant_onnx_convert_load")]["config"]["optimize_layouts"] is True


def test_multiple_loads_explicit_bindings_and_completed_pipeline():
    feature = get_available_features()["convert_model"]()
    run = Run(
        features=[feature],
        pipeline=[
            {"id": "first", "uses": "load"},
            {"id": "second", "uses": "load"},
            {"id": "build", "inputs": {"model": "first.model"}},
        ],
    )
    assert run.pipeline.specs[stage_key("build")]["inputs"]["model"] == "first.model"
    assert run.pipeline.specs[stage_key("convert_model_first")]["inputs"]["model"] == "first.model"
    assert run.pipeline.specs[stage_key("convert_model_second")]["inputs"]["model"] == "second.model"
    plain = Run(pipeline=["load", "build"])
    plain.completed[stage_key("load")] = True
    with pytest.raises(ValueError, match="after stages have completed"):
        plain.add_features([feature])


def test_quantization_annotations_keep_referenced_values(tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    nodes = [h.make_node("Transpose", ["x"], ["a"], perm=[1, 0]), h.make_node("Transpose", ["a"], ["y"], perm=[1, 0])]
    proto = model(nodes, [tensor("x", [2, 3])], [tensor("y", [2, 3])])
    annotation = proto.graph.quantization_annotation.add()
    annotation.tensor_name = "a"
    result, _ = check(tmp_path, proto, {"x": np.ones((2, 3), np.float32)})
    assert any("a" in node.output for node in result.graph.node)
    assert result.graph.quantization_annotation[0].tensor_name == "a"


def test_build_does_not_reuse_source_metadata_for_same_named_conversion(tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    source = tmp_path / "converted.onnx"
    shape = [1, 2, 3, 4]
    onnx.save(model([h.make_node("Identity", ["x"], ["y"])], [tensor("x", shape)], [tensor("y", shape)]), source)
    frontend = SimpleNamespace(
        name="test",
        config={},
        DEFAULTS={},
        generate_artifacts=lambda model: [
            Artifact("converted.onnx", path=source, fmt=ArtifactFormat.PATH, flags=["model"])
        ],
        process_metadata=lambda model, cfg: [],
    )
    metadata = []
    backend = SimpleNamespace(
        name="test",
        config={},
        DEFAULTS={},
        needs_target=False,
        supported_formats=["onnx"],
        reconfigure=lambda: None,
        load_model=lambda model, **kwargs: metadata.append(kwargs),
        generate_artifacts=lambda: [],
    )
    feature = get_available_features()["convert_model"](config={"convert_model.input_layouts": {"x": ["NHWC", "NCHW"]}})
    run = Run(
        features=[feature],
        model=Model("converted", [source], config={"converted.input_shapes": {"x": shape}}),
        frontends=[frontend],
        backend=backend,
        framework=SimpleNamespace(name="test", config={}, DEFAULTS={}),
        pipeline=["load", "build"],
    )
    run.dir = tmp_path / "run"
    run.dir.mkdir()
    run.process(until="done")
    assert not run.failing, run.reason
    assert metadata[0]["input_shapes"] is None


def test_pointwise_chain_with_nonidentity_composed_permutation(tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4) - 12
    first, second = [2, 1, 0], [1, 0, 2]
    nodes = [
        h.make_node("Transpose", ["x"], ["a"], perm=first),
        h.make_node("Relu", ["a"], ["b"]),
        h.make_node("Transpose", ["b"], ["y"], perm=second),
    ]
    output_shape = x.transpose(first).transpose(second).shape
    _, metrics = check(tmp_path, model(nodes, [tensor("x", x.shape)], [tensor("y", output_shape)]), {"x": x})
    assert metrics["Layout transposes after"] == 1
    assert metrics["Layout pointwise_chains_normalized"] == 1
