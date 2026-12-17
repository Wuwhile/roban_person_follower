"""Run on the development PC with onnx==1.18.0. The robot only needs ONNX Runtime."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import onnx

from roban_person_follower.reid import MODEL_HASH, MODEL_PATH

URL = "https://huggingface.co/anriha/osnet_x0_25_msmt17/resolve/main/osnet_x0_25_msmt17.onnx"
ORIGINAL_HASH = "e78604f4ccda49b8f41cd0f8f7303800ce75d2361895ebb0729513c1bf53d277"


def prepare(data):
    if hashlib.sha256(data).hexdigest() != ORIGINAL_HASH:
        raise ValueError("Unexpected OSNet download checksum")
    model = onnx.load_model_from_string(data)
    for value in (model.graph.input[0], model.graph.output[0]):
        value.type.tensor_type.shape.dim[0].dim_value = 1
    onnx.checker.check_model(model)
    result = model.SerializeToString()
    if hashlib.sha256(result).hexdigest() != MODEL_HASH:
        raise ValueError("Unexpected batch-one OSNet checksum")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=30) as stream:
            raw = stream.read(1200000)
    converted = prepare(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        output.write(converted)
    print(args.output)
