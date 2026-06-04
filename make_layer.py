import sys, json
from google.protobuf import text_format
from caffe.proto import caffe_pb2  # caffe 설치 시 제공되는 python 모듈

def main():
    if len(sys.argv) != 2:
        print("Usage: python dump_caffemodel_layers.py <model.caffemodel>")
        sys.exit(1)
    path = sys.argv[1]
    net = caffe_pb2.NetParameter()
    with open(path, "rb") as f:
        net.MergeFromString(f.read())

    # new format: net.layer[], legacy: net.layers[]
    layers = list(net.layer) if len(net.layer) > 0 else list(net.layers)
    out = []
    for L in layers:
        info = {
            "name": L.name,
            "type": L.type if isinstance(L.type, str) else str(L.type),
            "num_blobs": len(L.blobs),
            "blob_shapes": []
        }
        for b in L.blobs:
            # shape may be in shape.dim or legacy num/chan/height/width
            if b.shape.dim:
                info["blob_shapes"].append(list(b.shape.dim))
            else:
                info["blob_shapes"].append([b.num, b.channels, b.height, b.width])
        out.append(info)

    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()