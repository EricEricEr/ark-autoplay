"""纯 Protobuf ONNX IR 读写与张量编解码工具（零外部 `onnx` 包依赖）。

当运行环境未安装可选包 `onnx` 时，直接通过 `google.protobuf` 构造标准
ONNX Proto3 消息定义（`ModelProto` / `GraphProto` / `NodeProto` / `TensorProto`），
从而支持 ONNX 计算图解析、权重提取、INT8 量化图改写与序列化保存。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

# 标准 ONNX TensorProto.DataType 枚举值
TENSOR_TYPE_FLOAT = 1
TENSOR_TYPE_UINT8 = 2
TENSOR_TYPE_INT8 = 3
TENSOR_TYPE_UINT16 = 4
TENSOR_TYPE_INT16 = 5
TENSOR_TYPE_INT32 = 6
TENSOR_TYPE_INT64 = 7
TENSOR_TYPE_BOOL = 9
TENSOR_TYPE_FLOAT16 = 10
TENSOR_TYPE_DOUBLE = 11

# 标准 ONNX AttributeProto.AttributeType 枚举值
ATTR_FLOAT = 1
ATTR_INT = 2
ATTR_STRING = 3
ATTR_TENSOR = 4
ATTR_GRAPH = 5
ATTR_FLOATS = 6
ATTR_INTS = 7
ATTR_STRINGS = 8

_NP_TO_ONNX_DTYPE: dict[np.dtype[Any], int] = {
    np.dtype("float32"): TENSOR_TYPE_FLOAT,
    np.dtype("uint8"): TENSOR_TYPE_UINT8,
    np.dtype("int8"): TENSOR_TYPE_INT8,
    np.dtype("uint16"): TENSOR_TYPE_UINT16,
    np.dtype("int16"): TENSOR_TYPE_INT16,
    np.dtype("int32"): TENSOR_TYPE_INT32,
    np.dtype("int64"): TENSOR_TYPE_INT64,
    np.dtype("bool"): TENSOR_TYPE_BOOL,
    np.dtype("float16"): TENSOR_TYPE_FLOAT16,
    np.dtype("float64"): TENSOR_TYPE_DOUBLE,
}

_ONNX_TO_NP_DTYPE: dict[int, np.dtype[Any]] = {
    v: k for k, v in _NP_TO_ONNX_DTYPE.items()
}


@dataclass(frozen=True)
class OnnxProtoClasses:
    """动态构建的 ONNX Protobuf 消息类集合。"""

    ModelProto: Any
    GraphProto: Any
    NodeProto: Any
    TensorProto: Any
    AttributeProto: Any
    ValueInfoProto: Any
    TypeProto: Any
    TensorTypeProto: Any
    TensorShapeProto: Any
    Dimension: Any
    OperatorSetIdProto: Any
    StringStringEntryProto: Any


_CACHED_CLASSES: OnnxProtoClasses | None = None


def get_onnx_proto_classes() -> OnnxProtoClasses:
    """获取标准 ONNX Proto3 消息类（单例缓存，线程安全可重复调用）。"""
    global _CACHED_CLASSES
    if _CACHED_CLASSES is not None:
        return _CACHED_CLASSES

    pkg_name = "ark_onnx_ir"
    file_name = "ark_onnx_ir_v3.proto"
    pool = descriptor_pool.Default()

    try:
        pool.FindFileByName(file_name)
    except KeyError:
        fdp = descriptor_pb2.FileDescriptorProto()
        fdp.name = file_name
        fdp.package = pkg_name
        fdp.syntax = "proto3"

        def add_msg(name: str) -> Any:
            msg = fdp.message_type.add()
            msg.name = name
            return msg

        def add_field(
            msg: Any,
            name: str,
            number: int,
            ftype: int,
            label: int = 1,
            type_name: str | None = None,
        ) -> None:
            field = msg.field.add()
            field.name = name
            field.number = number
            field.type = ftype
            field.label = label
            if type_name is not None:
                field.type_name = f".{pkg_name}.{type_name}"

        attr = add_msg("AttributeProto")
        for n, num, t, lbl, tn in (
            ("name", 1, 9, 1, None),
            ("f", 2, 2, 1, None),
            ("i", 3, 3, 1, None),
            ("s", 4, 12, 1, None),
            ("t", 5, 11, 1, "TensorProto"),
            ("g", 6, 11, 1, "GraphProto"),
            ("floats", 7, 2, 3, None),
            ("ints", 8, 3, 3, None),
            ("strings", 9, 12, 3, None),
            ("tensors", 10, 11, 3, "TensorProto"),
            ("graphs", 11, 11, 3, "GraphProto"),
            ("doc_string", 13, 9, 1, None),
            ("type", 20, 5, 1, None),
            ("ref_attr_name", 21, 9, 1, None),
        ):
            add_field(attr, n, num, t, lbl, tn)

        node = add_msg("NodeProto")
        for n, num, t, lbl, tn in (
            ("input", 1, 9, 3, None),
            ("output", 2, 9, 3, None),
            ("name", 3, 9, 1, None),
            ("op_type", 4, 9, 1, None),
            ("attribute", 5, 11, 3, "AttributeProto"),
            ("doc_string", 6, 9, 1, None),
            ("domain", 7, 9, 1, None),
        ):
            add_field(node, n, num, t, lbl, tn)

        tensor = add_msg("TensorProto")
        for n, num, t, lbl, tn in (
            ("dims", 1, 3, 3, None),
            ("data_type", 2, 5, 1, None),
            ("float_data", 4, 2, 3, None),
            ("int32_data", 5, 5, 3, None),
            ("string_data", 6, 12, 3, None),
            ("int64_data", 7, 3, 3, None),
            ("name", 8, 9, 1, None),
            ("raw_data", 9, 12, 1, None),
            ("double_data", 10, 1, 3, None),
            ("uint64_data", 11, 4, 3, None),
            ("doc_string", 12, 9, 1, None),
            ("data_location", 14, 5, 1, None),
        ):
            add_field(tensor, n, num, t, lbl, tn)

        dim = add_msg("Dimension")
        add_field(dim, "dim_value", 1, 3)
        add_field(dim, "dim_param", 2, 9)
        add_field(dim, "denotation", 3, 9)

        shape = add_msg("TensorShapeProto")
        add_field(shape, "dim", 1, 11, 3, "Dimension")

        ttype = add_msg("TensorTypeProto")
        add_field(ttype, "elem_type", 1, 5)
        add_field(ttype, "shape", 2, 11, 1, "TensorShapeProto")

        tp = add_msg("TypeProto")
        add_field(tp, "tensor_type", 1, 11, 1, "TensorTypeProto")
        add_field(tp, "denotation", 6, 9)

        vi = add_msg("ValueInfoProto")
        add_field(vi, "name", 1, 9)
        add_field(vi, "type", 2, 11, 1, "TypeProto")
        add_field(vi, "doc_string", 3, 9)

        graph = add_msg("GraphProto")
        for n, num, t, lbl, tn in (
            ("node", 1, 11, 3, "NodeProto"),
            ("name", 2, 9, 1, None),
            ("initializer", 5, 11, 3, "TensorProto"),
            ("doc_string", 10, 9, 1, None),
            ("input", 11, 11, 3, "ValueInfoProto"),
            ("output", 12, 11, 3, "ValueInfoProto"),
            ("value_info", 13, 11, 3, "ValueInfoProto"),
        ):
            add_field(graph, n, num, t, lbl, tn)

        opset = add_msg("OperatorSetIdProto")
        add_field(opset, "domain", 1, 9)
        add_field(opset, "version", 2, 3)

        meta = add_msg("StringStringEntryProto")
        add_field(meta, "key", 1, 9)
        add_field(meta, "value", 2, 9)

        model = add_msg("ModelProto")
        for n, num, t, lbl, tn in (
            ("ir_version", 1, 3, 1, None),
            ("producer_name", 2, 9, 1, None),
            ("producer_version", 3, 9, 1, None),
            ("domain", 4, 9, 1, None),
            ("model_version", 5, 3, 1, None),
            ("doc_string", 6, 9, 1, None),
            ("graph", 7, 11, 1, "GraphProto"),
            ("opset_import", 8, 11, 3, "OperatorSetIdProto"),
            ("metadata_props", 14, 11, 3, "StringStringEntryProto"),
        ):
            add_field(model, n, num, t, lbl, tn)

        pool.AddSerializedFile(fdp.SerializeToString())

    def _cls(name: str) -> Any:
        return message_factory.GetMessageClass(
            pool.FindMessageTypeByName(f"{pkg_name}.{name}")
        )

    _CACHED_CLASSES = OnnxProtoClasses(
        ModelProto=_cls("ModelProto"),
        GraphProto=_cls("GraphProto"),
        NodeProto=_cls("NodeProto"),
        TensorProto=_cls("TensorProto"),
        AttributeProto=_cls("AttributeProto"),
        ValueInfoProto=_cls("ValueInfoProto"),
        TypeProto=_cls("TypeProto"),
        TensorTypeProto=_cls("TensorTypeProto"),
        TensorShapeProto=_cls("TensorShapeProto"),
        Dimension=_cls("Dimension"),
        OperatorSetIdProto=_cls("OperatorSetIdProto"),
        StringStringEntryProto=_cls("StringStringEntryProto"),
    )
    return _CACHED_CLASSES


def read_onnx(path: str | Path) -> Any:
    """从磁盘读取 ONNX ModelProto。"""
    proto = get_onnx_proto_classes()
    data = Path(path).read_bytes()
    return proto.ModelProto.FromString(data)


def write_onnx(model_proto: Any, path: str | Path) -> Path:
    """将 ONNX ModelProto 序列化写入磁盘。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(model_proto.SerializeToString())
    return out


def tensor_to_numpy(tensor_proto: Any) -> np.ndarray:
    """将 ONNX TensorProto 解码为 numpy 数组。"""
    dt = _ONNX_TO_NP_DTYPE.get(int(tensor_proto.data_type))
    if dt is None:
        raise ValueError(
            f"不支持的 ONNX TensorProto data_type={tensor_proto.data_type} ({tensor_proto.name})"
        )
    dims = list(tensor_proto.dims)
    if tensor_proto.raw_data:
        return np.frombuffer(tensor_proto.raw_data, dtype=dt).reshape(dims).copy()
    if tensor_proto.float_data:
        return np.asarray(tensor_proto.float_data, dtype=dt).reshape(dims)
    if tensor_proto.int32_data:
        return np.asarray(tensor_proto.int32_data, dtype=dt).reshape(dims)
    if tensor_proto.int64_data:
        return np.asarray(tensor_proto.int64_data, dtype=dt).reshape(dims)
    if tensor_proto.double_data:
        return np.asarray(tensor_proto.double_data, dtype=dt).reshape(dims)
    if tensor_proto.uint64_data:
        return np.asarray(tensor_proto.uint64_data, dtype=dt).reshape(dims)
    return np.empty(dims, dtype=dt)


def numpy_to_tensor(array: np.ndarray, name: str) -> Any:
    """将 numpy 数组编码为 ONNX TensorProto（raw_data 紧凑存储）。"""
    proto = get_onnx_proto_classes()
    arr = np.ascontiguousarray(array)
    onnx_dt = _NP_TO_ONNX_DTYPE.get(arr.dtype)
    if onnx_dt is None:
        raise ValueError(f"不支持的 numpy dtype={arr.dtype} ({name})")
    tensor = proto.TensorProto()
    tensor.name = name
    tensor.dims.extend(int(d) for d in arr.shape)
    tensor.data_type = onnx_dt
    tensor.raw_data = arr.tobytes()
    return tensor


def make_int_attr(name: str, value: int) -> Any:
    """构造整型 AttributeProto。"""
    proto = get_onnx_proto_classes()
    return proto.AttributeProto(name=name, i=int(value), type=ATTR_INT)


def make_float_attr(name: str, value: float) -> Any:
    """构造浮点 AttributeProto。"""
    proto = get_onnx_proto_classes()
    return proto.AttributeProto(name=name, f=float(value), type=ATTR_FLOAT)


def make_tensor_value_info(name: str, elem_type: int, dims: list[int | str] | None = None) -> Any:
    """构造 ValueInfoProto（用于补充输出节点以抓取校准激活）。"""
    proto = get_onnx_proto_classes()
    shape_dims = []
    for d in dims or ():
        if isinstance(d, int):
            shape_dims.append(proto.Dimension(dim_value=d))
        else:
            shape_dims.append(proto.Dimension(dim_param=str(d)))
    return proto.ValueInfoProto(
        name=name,
        type=proto.TypeProto(
            tensor_type=proto.TensorTypeProto(
                elem_type=elem_type,
                shape=proto.TensorShapeProto(dim=shape_dims),
            )
        ),
    )
