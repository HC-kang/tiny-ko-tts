"""FP32 ONNX를 INT8로 바꾼다.

    python -m tiny_ko_tts.quantize --input tiny-ko-tts.onnx --output tiny-ko-tts-int8.onnx

가중치만 미리 INT8로 바꾸고 활성값은 실행할 때 범위를 재는 동적 양자화다. 바꾸는 연산은 다음과 같다.

    MatMul(학습한 가중치)  INT8. 출력 채널마다 배율을 따로 둔다(per-channel).
    Gather(임베딩)         INT8.
    Conv                   FP32로 남긴다. 학습한 합성곱은 길이 예측기와 깊이별 합성곱뿐이라 줄여도 몇십만 바이트다.
    STFT와 켑스트럼 상수   FP32로 남긴다. 고정된 삼각함수 표라서 반올림하면 소리에 바로 잡음이 섞인다.
"""

import argparse
from pathlib import Path
import tempfile

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

from .export import set_metadata

OPERATORS = ("MatMul", "Gemm", "Gather")
SIZE_LIMIT = 9_000_000


def quantize(source, target, operators=OPERATORS, per_channel=True, exclude=()):
    """양자화한 연산의 개수를 {연산: 개수}로 돌려준다. ``exclude``는 FP32로 남길 노드 이름의 앞부분이다(예: "/harmonic/")."""
    model = onnx.load(str(source))
    weights = {value.name for value in model.graph.initializer if value.data_type == onnx.TensorProto.FLOAT}
    chosen = [node for node in model.graph.node if node.op_type in operators and weights & set(node.input)
              and not any(node.name.startswith(prefix) for prefix in exclude)]
    if not chosen:
        raise ValueError("양자화할 가중치가 없습니다. FP32 ONNX인지 확인하세요")
    counts = {name: sum(node.op_type == name for node in chosen) for name in operators}
    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory) / "int8.onnx"
        quantize_dynamic(str(source), str(temporary), op_types_to_quantize=list(operators), nodes_to_quantize=[node.name for node in chosen],
                         per_channel=per_channel, weight_type=QuantType.QInt8)
        result = onnx.load(str(temporary))
    set_metadata(result, {**{p.key: p.value for p in model.metadata_props}, "quantization": "int8-dynamic"})
    onnx.checker.check_model(result)
    onnx.save(result, str(target))
    return {name: count for name, count in counts.items() if count}


def main():
    parser = argparse.ArgumentParser(description="Quantize an exported ONNX model to INT8")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keep-float", nargs="*", default=(), metavar="NODE", help="FP32로 남길 노드 이름의 앞부분")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = quantize(args.input, args.output, exclude=tuple(args.keep_float))
    size = args.output.stat().st_size
    print(f"{args.output}: {size:,}바이트, 양자화한 연산 {counts}")
    if size > SIZE_LIMIT:
        raise SystemExit(f"목표 {SIZE_LIMIT:,}바이트보다 큽니다")


if __name__ == "__main__":
    main()
