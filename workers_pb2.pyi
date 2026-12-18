from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Part(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    PART_UNSPECIFIED: _ClassVar[Part]
    PART_FIRST: _ClassVar[Part]
    PART_SECOND: _ClassVar[Part]
    PART_FULL: _ClassVar[Part]

class DType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    DTYPE_UNSPECIFIED: _ClassVar[DType]
    FLOAT32: _ClassVar[DType]
    FLOAT16: _ClassVar[DType]
PART_UNSPECIFIED: Part
PART_FIRST: Part
PART_SECOND: Part
PART_FULL: Part
DTYPE_UNSPECIFIED: DType
FLOAT32: DType
FLOAT16: DType

class InferResponse(_message.Message):
    __slots__ = ("request_id", "shape", "dtype", "payload", "label", "confidence")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    PAYLOAD_FIELD_NUMBER: _ClassVar[int]
    LABEL_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    request_id: int
    shape: _containers.RepeatedScalarFieldContainer[int]
    dtype: DType
    payload: bytes
    label: bool
    confidence: float
    def __init__(self, request_id: _Optional[int] = ..., shape: _Optional[_Iterable[int]] = ..., dtype: _Optional[_Union[DType, str]] = ..., payload: _Optional[bytes] = ..., label: _Optional[bool] = ..., confidence: _Optional[float] = ...) -> None: ...

class InferRequest(_message.Message):
    __slots__ = ("request_id", "cut", "shape", "dtype", "payload", "part")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    CUT_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    PAYLOAD_FIELD_NUMBER: _ClassVar[int]
    PART_FIELD_NUMBER: _ClassVar[int]
    request_id: int
    cut: int
    shape: _containers.RepeatedScalarFieldContainer[int]
    dtype: DType
    payload: bytes
    part: Part
    def __init__(self, request_id: _Optional[int] = ..., cut: _Optional[int] = ..., shape: _Optional[_Iterable[int]] = ..., dtype: _Optional[_Union[DType, str]] = ..., payload: _Optional[bytes] = ..., part: _Optional[_Union[Part, str]] = ...) -> None: ...
