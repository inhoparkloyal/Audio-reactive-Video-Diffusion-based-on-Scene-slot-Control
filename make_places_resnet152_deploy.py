import os, sys, json, re, tempfile
from typing import List, Dict, Tuple
import numpy as np
import cv2

from caffe.proto import caffe_pb2  # caffe 설치 필요
from google.protobuf import text_format

def ln(s): return s + "\n"

# -------- low-level prototxt blocks --------
def conv(name, bottom, num_out, k, s=1, p=0, bias=False):
    return "".join([
        ln(f'layer {{ name: "{name}" type: "Convolution" bottom: "{bottom}" top: "{name}"'),
        ln('  convolution_param {'),
        ln(f'    num_output: {num_out} kernel_size: {k} stride: {s} pad: {p}'),
        ln(f'    bias_term: {"true" if bias else "false"}'),
        ln('    weight_filler { type: "msra" }'),
        ln('  }'),
        ln('}')
    ])

def bn(name, bottom, eps=1e-5):
    return "".join([
        ln(f'layer {{ name: "{name}" type: "BatchNorm" bottom: "{bottom}" top: "{bottom}"'),
        ln(f'  batch_norm_param {{ use_global_stats: true eps: {eps:.1e} }}'),
        ln('}')
    ])

def scale(name, bottom, bias=True):
    return "".join([
        ln(f'layer {{ name: "{name}" type: "Scale" bottom: "{bottom}" top: "{bottom}"'),
        ln(f'  scale_param {{ bias_term: {"true" if bias else "false"} }}'),
        ln('}')
    ])

def relu(name, bottom):
    return ln(f'layer {{ name: "{name}" type: "ReLU" bottom: "{bottom}" top: "{bottom}" }}')

def eltwise(name, a, b):
    return "".join([
        ln(f'layer {{ name: "{name}" type: "Eltwise" bottom: "{a}" bottom: "{b}" top: "{name}"'),
        ln('  eltwise_param { operation: SUM }'),
        ln('}')
    ])

def pool(name, bottom, global_pool=False, k=3, s=2, pool_type="MAX"):
    if global_pool:
        return "".join([
            ln(f'layer {{ name: "{name}" type: "Pooling" bottom: "{bottom}" top: "{name}"'),
            ln('  pooling_param { pool: AVE global_pooling: true }'),
            ln('}')
        ])
    else:
        return "".join([
            ln(f'layer {{ name: "{name}" type: "Pooling" bottom: "{bottom}" top: "{name}"'),
            ln(f'  pooling_param {{ pool: {pool_type} kernel_size: {k} stride: {s} }}'),
            ln('}')
        ])

def fc(name, bottom, num_out):
    return "".join([
        ln(f'layer {{ name: "{name}" type: "InnerProduct" bottom: "{bottom}" top: "{name}"'),
        ln(f'  inner_product_param {{ num_output: {num_out} weight_filler {{ type: "msra" }} bias_term: true }}'),
        ln('}')
    ])

def softmax(name, bottom):
    return ln(f'layer {{ name: "{name}" type: "Softmax" bottom: "{bottom}" top: "{name}" }}')

def bottleneck(stage, letter, bottom, base, out, stride, use_proj,
               bn_prefix, sc_prefix):
    b2a = f"res{stage}{letter}_branch2a"
    b2b = f"res{stage}{letter}_branch2b"
    b2c = f"res{stage}{letter}_branch2c"
    s = []
    # 1x1
    s.append(conv(b2a, bottom, base, k=1, s=stride, p=0))
    s.append(bn(f"{bn_prefix}{stage}{letter}_branch2a", b2a))
    s.append(scale(f"{sc_prefix}{stage}{letter}_branch2a", b2a))
    s.append(relu(f"{b2a}_relu", b2a))
    # 3x3
    s.append(conv(b2b, b2a, base, k=3, s=1, p=1))
    s.append(bn(f"{bn_prefix}{stage}{letter}_branch2b", b2b))
    s.append(scale(f"{sc_prefix}{stage}{letter}_branch2b", b2b))
    s.append(relu(f"{b2b}_relu", b2b))
    # 1x1
    s.append(conv(b2c, b2b, out, k=1, s=1, p=0))
    s.append(bn(f"{bn_prefix}{stage}{letter}_branch2c", b2c))
    s.append(scale(f"{sc_prefix}{stage}{letter}_branch2c", b2c))
    shortcut = bottom
    if use_proj:
        sc = f"res{stage}{letter}_branch1"
        s.append(conv(sc, bottom, out, k=1, s=stride, p=0))
        s.append(bn(f"{bn_prefix}{stage}{letter}_branch1", sc))
        s.append(scale(f"{sc_prefix}{stage}{letter}_branch1", sc))
        shortcut = sc
    res = f"res{stage}{letter}"
    s.append(eltwise(res, b2c, shortcut))
    s.append(relu(f"{res}_relu", res))
    return "".join(s), res

# -------- read caffemodel & infer names --------
def load_caffemodel_layers(path:str):
    net = caffe_pb2.NetParameter()
    with open(path, "rb") as f:
        net.MergeFromString(f.read())
    layers = list(net.layer) if len(net.layer)>0 else list(net.layers)
    names = [L.name for L in layers]
    types = {L.name: (L.type if isinstance(L.type,str) else str(L.type)) for L in layers}
    return names, types

def pick_name(cands:List[str], existing:Set[str], default:str):
    for c in cands:
        if c in existing: return c
    return default

def build_prototxt_from_caffemodel(caffemodel:str, num_classes:int=365) -> str:
    names, types = load_caffemodel_layers(caffemodel)
    S = set(names)

    # stem naming
    conv1_name = pick_name(
        ["conv1", "conv1_7x7_s2", "conv1_7x7_s2_bn_s2"], S, "conv1")
    bn1_name = pick_name(
        ["bn_conv1", "bn1", "bn1_7x7_s2", "bn_conv1_7x7_s2"], S, "bn_conv1")
    sc1_name = pick_name(
        ["scale_conv1", "scale1", "scale1_7x7_s2", "scale_conv1_7x7_s2"], S, "scale_conv1")
    pool1_name = pick_name(["pool1", "pool1_3x3_s2"], S, "pool1")
    pool5_name = pick_name(["pool5", "pool5-7x7_s1"], S, "pool5")

    # head(fc/prob) naming
    # 가장 뒤쪽 InnerProduct 추정
    fc_candidates = [n for n,t in types.items() if t=="InnerProduct"]
    fc_name = fc_candidates[-1] if fc_candidates else "fc365"
    prob_name = pick_name(["prob","prob1","softmax","softmax_prob"], S, "prob")

    # BN/Scale prefix 결정 (bn2a_branch2a 같은 스타일인지)
    # 데이터셋에 해당 접두사가 실제로 존재하는지 체크
    bn_prefix = "bn"
    sc_prefix = "scale"
    # 예: 'bn2a_branch2a' 가 있으면 ok, 없고 'bn_2a_branch2a' 만 있으면 접두사 바꿔야 함
    if not any(n.startswith("bn2") for n in names):
        if any(n.startswith("bn_2") for n in names):
            bn_prefix = "bn_"
    if not any(n.startswith("scale2") for n in names):
        if any(n.startswith("scale_2") for n in names):
            sc_prefix = "scale_"

    # 빌드 시작
    txt = []
    txt.append(ln('name: "ResNet-152-Places365"'))
    txt.append(ln('input: "data"'))
    txt.append(ln('input_shape { dim: 1 dim: 3 dim: 224 dim: 224 }'))

    # stem
    txt.append(conv(conv1_name, "data", 64, k=7, s=2, p=3))
    txt.append(bn(bn1_name, conv1_name))
    txt.append(scale(sc1_name, conv1_name))
    txt.append(relu(f"{conv1_name}_relu", conv1_name))
    txt.append(pool(pool1_name, conv1_name, False, k=3, s=2, pool_type="MAX"))

    # stages config
    cfg = [(2, 3, 64, 256, 1),
           (3, 8, 128, 512, 2),
           (4, 36, 256, 1024, 2),
           (5, 3, 512, 2048, 2)]
    bottom = pool1_name
    letters = "abcdefghijklmnopqrstuvwxyz"
    for stage, n, base, out, fst in cfg:
        for i in range(n):
            letter = letters[i]
            block, bottom = bottleneck(stage, letter, bottom, base, out,
                                       stride=(fst if i==0 else 1),
                                       use_proj=(i==0),
                                       bn_prefix=bn_prefix,
                                       sc_prefix=sc_prefix)
            txt.append(block)

    # head
    txt.append(pool(pool5_name, bottom, global_pool=True))
    txt.append(fc(fc_name, pool5_name, num_classes))
    txt.append(softmax(prob_name, fc_name))
    return "".join(txt)

def test_with_opencv(prototxt_path:str, caffemodel:str, prob_blob:str="prob"):
    net = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel)
    blob = np.zeros((1,3,224,224), np.float32)
    net.setInput(blob)
    out = net.forward(prob_blob)
    return out.shape

def main():
    if len(sys.argv) < 3:
        print("Usage: python make_places_resnet152_deploy.py <model.caffemodel> <out.prototxt> [num_classes=365]")
        sys.exit(1)
    caffemodel = sys.argv[1]
    out_path = sys.argv[2]
    num_classes = int(sys.argv[3]) if len(sys.argv) > 3 else 365

    prototxt_str = build_prototxt_from_caffemodel(caffemodel, num_classes=num_classes)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(prototxt_str)

    # prob 이름들 순회 테스트
    for prob_name in ["prob","prob1","softmax","softmax_prob"]:
        try:
            _ = test_with_opencv(out_path, caffemodel, prob_blob=prob_name)
            print(f"[OK] OpenCV forward works with prob blob: {prob_name}")
            return
        except Exception as e:
            last_err = e
    print(f"[WARN] Forward failed. Last error: {last_err}")

if __name__ == "__main__":
    main()