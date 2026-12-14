"""Conservative internal-layout normalization for portable ONNX graphs.

No custom operators or arithmetic reassociation are introduced. Standard Conv
and pooling layouts remain channel-first. All rewrites preserve graph I/O.
"""

from collections import Counter, defaultdict
from copy import deepcopy

# These operators commute with an axis permutation and have one data input.
# Axis-dependent operators (Softmax, reductions, normalization, etc.) are not here.
POINTWISE = {
    "Abs",
    "Cast",
    "Ceil",
    "Elu",
    "Exp",
    "Floor",
    "Identity",
    "LeakyRelu",
    "Log",
    "Neg",
    "Reciprocal",
    "Relu",
    "Round",
    "Sigmoid",
    "Sqrt",
    "Tanh",
}


def _standard(node, op=None):
    return node.domain in ("", "ai.onnx") and (op is None or node.op_type == op)


def _subgraphs(node):
    import onnx

    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.GRAPH:
            yield attr.g
        elif attr.type == onnx.AttributeProto.GRAPHS:
            yield from attr.graphs


def _references(graph):
    # Over-approximate lexical captures: a captured outer value must never be
    # removed or renamed, even if it has no direct consumer in the outer graph.
    result = set()
    for node in graph.node:
        result.update(node.input)
        for child in _subgraphs(node):
            result.update(_references(child))
    return result


def _perm(node, rank=None):
    for attr in node.attribute:
        if attr.name == "perm":
            value = list(attr.ints)
            if sorted(value) != list(range(len(value))):
                return None
            return value
    return list(reversed(range(rank))) if rank is not None else None


def _set_perm(node, perm):
    from onnx import helper

    del node.attribute[:]
    node.attribute.append(helper.make_attribute("perm", perm))


def _count_transposes(graph):
    return sum(
        int(_standard(node, "Transpose")) + sum(_count_transposes(child) for child in _subgraphs(node))
        for node in graph.node
    )


def _optimize_graph(graph, stats):
    import numpy as np
    from onnx import helper, numpy_helper

    for node in graph.node:
        for child in _subgraphs(node):
            _optimize_graph(child, stats)
    protected = {value.name for value in graph.output}
    for annotation in graph.quantization_annotation:
        protected.add(annotation.tensor_name)
        protected.update(parameter.value for parameter in annotation.quant_parameter_tensor_names)
    for node in graph.node:
        for child in _subgraphs(node):
            protected.update(_references(child))
    graph_inputs = {value.name for value in graph.input}
    stale = set()

    def remove(nodes):
        for node in nodes:
            stale.update(node.output)
            graph.node.remove(node)

    while True:
        producers = {name: node for node in graph.node for name in node.output if name}
        consumers = defaultdict(list)
        for node in graph.node:
            for name in node.input:
                consumers[name].append(node)
        initializers = {value.name: value for value in graph.initializer}
        ranks = {value.name: len(value.dims) for value in graph.initializer}
        ranks.update(
            {
                value.name: len(value.type.tensor_type.shape.dim)
                for value in list(graph.input) + list(graph.output) + list(graph.value_info)
                if value.type.HasField("tensor_type") and value.type.tensor_type.HasField("shape")
            }
        )
        changed = False
        for node in list(graph.node):
            if not _standard(node):
                continue
            if node.op_type == "Transpose":
                source, output = node.input[0], node.output[0]
                perm = _perm(node, ranks.get(source))
                # Normalize constant/weight layout instead of executing a runtime
                # transpose. Overridable initializer inputs must remain dynamic.
                if source in initializers and source not in graph_inputs and perm is not None:
                    array = numpy_helper.to_array(initializers[source])
                    if array.dtype.hasobject:
                        continue
                    graph.initializer.append(numpy_helper.from_array(np.transpose(array, perm).copy(), output))
                    if len(consumers[source]) == 1 and source not in protected:
                        graph.initializer.remove(initializers[source])
                    remove([node])
                    stats["constant_transposes_folded"] += 1
                    changed = True
                    break
                if perm is not None and perm == list(range(len(perm))):
                    node.op_type = "Identity"
                    del node.attribute[:]
                    stats["identity_transposes_removed"] += 1
                    changed = True
                    break
                parent = producers.get(source)
                if parent is not None and _standard(parent, "Transpose"):
                    first = _perm(parent, len(perm) if perm is not None else ranks.get(parent.input[0]))
                    second = _perm(node, len(first) if first is not None else None)
                    if first is not None and second is not None and len(first) == len(second):
                        node.input[0] = parent.input[0]
                        _set_perm(node, [first[index] for index in second])
                        if len(consumers[source]) == 1 and source not in protected:
                            remove([parent])
                        stats["transpose_pairs_composed"] += 1
                        changed = True
                        break
                # Move a single-use chain of pointwise operators into the
                # producer's layout and compose its bounding transposes.
                if output not in protected and len(consumers[output]) == 1:
                    chain = []
                    following = consumers[output][0]
                    while (
                        _standard(following)
                        and following.op_type in POINTWISE
                        and len(following.input) == len(following.output) == 1
                        and following.output[0] not in protected
                        and len(consumers[following.output[0]]) == 1
                    ):
                        chain.append(following)
                        following = consumers[following.output[0]][0]
                    if chain and _standard(following, "Transpose"):
                        first = _perm(node, ranks.get(source))
                        second = _perm(following, len(first) if first is not None else None)
                        if first is not None and second is not None and len(first) == len(second):
                            combined = [first[index] for index in second]
                            chain[0].input[0] = source
                            stale.update(name for unary in chain for name in unary.output)
                            remove([node])
                            if combined == list(range(len(combined))):
                                chain[-1].output[0] = following.output[0]
                                remove([following])
                            else:
                                _set_perm(following, combined)
                            stats["pointwise_chains_normalized"] += 1
                            changed = True
                            break
            if node.op_type == "Gemm":
                for index, attribute in ((0, "transA"), (1, "transB")):
                    source = node.input[index]
                    parent = producers.get(source)
                    if (
                        parent is None
                        or not _standard(parent, "Transpose")
                        or _perm(parent, ranks.get(parent.input[0])) != [1, 0]
                    ):
                        continue
                    current = next((attr.i for attr in node.attribute if attr.name == attribute), 0)
                    if current not in (0, 1):
                        continue
                    node.input[index] = parent.input[0]
                    for attr in list(node.attribute):
                        if attr.name == attribute:
                            node.attribute.remove(attr)
                    node.attribute.append(helper.make_attribute(attribute, 1 - current))
                    if len(consumers[source]) == 1 and source not in protected:
                        remove([parent])
                    stats["gemm_transposes_folded"] += 1
                    changed = True
                    break
                if changed:
                    break
            if node.op_type == "Identity" and node.output[0] not in protected:
                old, new = node.output[0], node.input[0]
                for consumer in consumers[old]:
                    for index, name in enumerate(consumer.input):
                        if name == old:
                            consumer.input[index] = new
                remove([node])
                changed = True
                break
            if node.op_type == "Transpose" and not consumers[node.output[0]] and node.output[0] not in protected:
                remove([node])
                changed = True
                break
        if not changed:
            break
    kept = [value for value in graph.value_info if value.name not in stale]
    del graph.value_info[:]
    graph.value_info.extend(kept)


def optimize_layouts(path):
    """Normalize supported internal layouts in place; return auditable counters."""
    import onnx

    model = onnx.load(path)
    onnx.checker.check_model(model)
    inputs, outputs = deepcopy(model.graph.input), deepcopy(model.graph.output)
    stats = Counter(
        {
            name: 0
            for name in (
                "constant_transposes_folded",
                "identity_transposes_removed",
                "transpose_pairs_composed",
                "pointwise_chains_normalized",
                "gemm_transposes_folded",
            )
        }
    )
    before = _count_transposes(model.graph)
    _optimize_graph(model.graph, stats)
    # Recompute intermediate shape information after changing internal layouts.
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    # Do not silently specialize a caller's symbolic/unspecified external shape.
    del model.graph.input[:]
    del model.graph.output[:]
    model.graph.input.extend(inputs)
    model.graph.output.extend(outputs)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return {
        "Layout transposes before": before,
        "Layout transposes after": _count_transposes(model.graph),
        **{f"Layout {name}": int(value) for name, value in stats.items()},
    }
