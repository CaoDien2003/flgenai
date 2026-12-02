from flwr.common import serde, typing as ftyping
from flwr.proto.transport_pb2 import ClientMessage, ServerMessage

_APPLIED = False


def _is_real_map(container) -> bool:
    """True for a genuine protobuf map container (dict-like), False for a repeated list of entries."""
    return hasattr(container, "items") and hasattr(container, "get")


def _fill_map(container, scalars: dict) -> None:
    """Write {key: Scalar proto} into either kind of container."""
    if _is_real_map(container):
        for k, v in scalars.items():
            container[k].CopyFrom(v)
    else:
        for k, v in scalars.items():
            entry = container.add()
            entry.key = k
            entry.value.CopyFrom(v)


def _read_map(container) -> dict:
    """Read either kind of container into {key: Scalar proto}."""
    if _is_real_map(container):
        return {k: container[k] for k in container}
    return {e.key: e.value for e in container}


def _metrics_from_proto(proto):
    return {k: serde.scalar_from_proto(v) for k, v in _read_map(proto).items()}


def _fit_ins_to_proto(ins):
    msg = ServerMessage.FitIns(parameters=serde.parameters_to_proto(ins.parameters))
    _fill_map(msg.config, serde.metrics_to_proto(ins.config))
    return msg


def _fit_res_to_proto(res):
    msg = ClientMessage.FitRes(parameters=serde.parameters_to_proto(res.parameters),
                               num_examples=res.num_examples)
    if res.metrics is not None:
        _fill_map(msg.metrics, serde.metrics_to_proto(res.metrics))
    return msg


def _evaluate_ins_to_proto(ins):
    msg = ServerMessage.EvaluateIns(parameters=serde.parameters_to_proto(ins.parameters))
    _fill_map(msg.config, serde.metrics_to_proto(ins.config))
    return msg


def _evaluate_res_to_proto(res):
    msg = ClientMessage.EvaluateRes(loss=res.loss, num_examples=res.num_examples)
    if res.metrics is not None:
        _fill_map(msg.metrics, serde.metrics_to_proto(res.metrics))
    return msg


def _self_test() -> None:
    """Round-trip a non-empty config / metrics through the (possibly patched) serde functions."""
    params = ftyping.Parameters(tensors=[b"x"], tensor_type="numpy.ndarray")
    cfg = {"server_round": 3, "gen_trigger": 1, "misclass_map": '{"a": [1, 2]}', "f": 0.5}
    ins = serde.fit_ins_from_proto(serde.fit_ins_to_proto(ftyping.FitIns(params, cfg)))
    assert ins.config == cfg, f"config round-trip mismatch: {ins.config}"
    res = serde.fit_res_from_proto(serde.fit_res_to_proto(
        ftyping.FitRes(parameters=params, num_examples=7, metrics={"train_loss": 0.25})))
    assert res.num_examples == 7 and res.metrics == {"train_loss": 0.25}, f"metrics mismatch: {res.metrics}"


def apply() -> str:
    """Patch flwr's serde only if the unpatched code is broken. Returns a short status string."""
    global _APPLIED
    try:
        import google.protobuf as pb
        pb_version = pb.__version__
    except Exception:
        pb_version = "?"
    try:
        _self_test()
        return f"flwr_compat: protobuf {pb_version} works natively, no patch needed"
    except Exception as first_error:
        if _APPLIED:
            raise
        serde.metrics_from_proto = _metrics_from_proto
        serde.fit_ins_to_proto = _fit_ins_to_proto
        serde.fit_res_to_proto = _fit_res_to_proto
        serde.evaluate_ins_to_proto = _evaluate_ins_to_proto
        serde.evaluate_res_to_proto = _evaluate_res_to_proto
        _APPLIED = True
        try:
            _self_test()
        except Exception as second_error:
            raise RuntimeError(
                f"flwr_compat could not make flwr work with protobuf {pb_version} "
                f"({type(second_error).__name__}: {second_error}). Install a compatible protobuf into a private "
                f"folder:  pip3 install --target ~/kt/pylibs_pb 'protobuf==3.20.3'  and put that folder first on "
                f"sys.path before importing flwr.") from second_error
        return (f"flwr_compat: protobuf {pb_version} is incompatible with flwr 0.19 "
                f"({type(first_error).__name__}) -> serde patched")